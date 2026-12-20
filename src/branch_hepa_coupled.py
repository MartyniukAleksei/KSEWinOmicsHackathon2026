"""Hepatocyte-coupled and multi-task head ablations (Priority 1).

Tests three ways to couple sparse cell heads (mtubes, tcell) with the dense
anchor cell (hepa, the only cell type certified across all 5 family-disjoint
folds), strictly inside each outer fold with honest inner early stopping:

  1. oof_feat    : Compute nested 5-fold OOF predictions of `anchor` on each
                   outer fold's training rows, and feed `hat_<anchor>` as an
                   extra feature to every non-anchor cell head. The anchor head
                   itself is untouched (identical to baseline `evaluate.py`).
  2. pooled_mt   : Single multi-task LightGBM trained on the stacked long table
                   (X, cell_onehot) across all `CELLS`, allowing shared trees
                   to learn general IRES activity from dense cells while cell
                   splits capture cell-type contrast.
  3. hepa_blend  : Keep independent heads, and mix each non-anchor cell's
                   standardized prediction with `+alpha * z(hat_anchor)` ONLY
                   or test whether a positive anchor prior fixes the degenerate
                   fold without hurting cluster / Block 4.

Every protocol uses `artifacts/folds.npz` via `cv.load_folds`.
OOF matrices are saved in contracted `(1686, len(CELLS))` shape via `cv.save_oof`.

Run:
  .venv/bin/python src/branch_hepa_coupled.py --mode oof_feat --protocols cluster family lofo
"""

from __future__ import annotations

import argparse
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

sys.path.insert(0, "src")
from branch_newfeat import build_augmented_features  # noqa: E402
from config import CELLS, SEEDS  # noqa: E402
from cv import PROTOCOLS, load_folds, save_oof  # noqa: E402
from evaluate import BASE_PARAMS, EARLY_STOP, INNER_FRACTION, N_ROUNDS, as_submission  # noqa: E402
from scoring import score  # noqa: E402


def _fit_lgb_honest(
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    seed: int,
    rng: np.random.Generator,
    params_override: dict | None = None,
) -> lgb.Booster:
    params = dict(BASE_PARAMS, seed=seed, bagging_seed=seed, feature_fraction_seed=seed)
    if params_override:
        params.update(params_override)
    perm = rng.permutation(len(y_tr))
    cut = int(round((1.0 - INNER_FRACTION) * len(y_tr)))
    fit_idx = perm[:cut]
    stop_idx = perm[cut:]
    valid = [lgb.Dataset(X_tr.iloc[stop_idx], label=y_tr[stop_idx])] if len(stop_idx) > 10 else None
    return lgb.train(
        params,
        lgb.Dataset(X_tr.iloc[fit_idx], label=y_tr[fit_idx]),
        num_boost_round=N_ROUNDS,
        valid_sets=valid,
        callbacks=[lgb.early_stopping(EARLY_STOP, verbose=False)] if valid else None,
    )


def oof_coupled_feat(
    X: pd.DataFrame,
    df: pd.DataFrame,
    folds,
    seed: int,
    anchor: str = "hepa",
    n_inner_oof: int = 5,
) -> dict[str, np.ndarray]:
    """Feed nested-OOF predictions of `anchor` as a feature to all other cells."""
    oof = {c: np.full(len(df), np.nan) for c in CELLS}
    rng = np.random.default_rng(seed)

    y_anchor = df[f"log2_{anchor}"].to_numpy(dtype=float)
    anchor_meas = np.isfinite(y_anchor)

    # Pre-fit anchor per outer fold (exact same honest model as evaluate.py),
    # and build leak-free nested OOF predictions on each outer fold's `tr`.
    outer_anchor_va: list[np.ndarray] = []
    outer_anchor_tr: list[np.ndarray] = []

    for tr, va in folds:
        trm = tr[anchor_meas[tr]]
        vam = va[anchor_meas[va]]
        if trm.size < 50 or vam.size == 0:
            outer_anchor_va.append(np.zeros(len(va), dtype=np.float32))
            outer_anchor_tr.append(np.zeros(len(tr), dtype=np.float32))
            continue

        # Outer anchor model -> predicts `va`
        m_outer = _fit_lgb_honest(X.iloc[trm], y_anchor[trm], seed, rng)
        pred_va = m_outer.predict(X.iloc[va], num_iteration=m_outer.best_iteration)
        oof[anchor][va] = pred_va
        outer_anchor_va.append(pred_va.astype(np.float32))

        # Nested K-fold OOF inside `tr` -> unbiased anchor predictions on `tr`
        pred_tr = np.full(len(tr), np.nan, dtype=np.float32)
        kf = KFold(n_splits=n_inner_oof, shuffle=True, random_state=seed)
        for in_tr_pos, in_va_pos in kf.split(tr):
            in_tr_idx = tr[in_tr_pos]
            in_tr_m = in_tr_idx[anchor_meas[in_tr_idx]]
            in_va_idx = tr[in_va_pos]
            m_in = _fit_lgb_honest(X.iloc[in_tr_m], y_anchor[in_tr_m], seed, rng)
            pred_tr[in_va_pos] = m_in.predict(X.iloc[in_va_idx], num_iteration=m_in.best_iteration)
        outer_anchor_tr.append(pred_tr)

    # Fit non-anchor cells using X + hat_<anchor>
    feat_col = f"oof_pred_{anchor}"
    for c in CELLS:
        if c == anchor:
            continue
        y = df[f"log2_{c}"].to_numpy(dtype=float)
        measured = np.isfinite(y)
        for fold_idx, (tr, va) in enumerate(folds):
            tr_mask = measured[tr]
            trm = tr[tr_mask]
            vam = va[measured[va]]
            if trm.size < 50 or vam.size == 0:
                continue
            X_tr_aug = X.iloc[trm].copy()
            X_tr_aug[feat_col] = outer_anchor_tr[fold_idx][tr_mask]
            X_va_aug = X.iloc[va].copy()
            X_va_aug[feat_col] = outer_anchor_va[fold_idx]

            model = _fit_lgb_honest(X_tr_aug, y[trm], seed, rng)
            oof[c][va] = model.predict(X_va_aug, num_iteration=model.best_iteration)

    return oof


def oof_pooled_mt(
    X: pd.DataFrame,
    df: pd.DataFrame,
    folds,
    seed: int,
    standardize_y: bool = False,
) -> dict[str, np.ndarray]:
    """Single multi-task LightGBM across all CELLS with cell one-hot indicators."""
    oof = {c: np.full(len(df), np.nan) for c in CELLS}
    rng = np.random.default_rng(seed)
    n_cells = len(CELLS)
    cell_cols = [f"_cell_{c}" for c in CELLS]
    ys = {c: df[f"log2_{c}"].to_numpy(dtype=float) for c in CELLS}

    for tr, va in folds:
        # Inner split on SEQUENCES (so all cells of a sequence stay together in fit or stop)
        perm = rng.permutation(len(tr))
        cut = int(round((1.0 - INNER_FRACTION) * len(tr)))
        seq_fit = tr[perm[:cut]]
        seq_stop = tr[perm[cut:]]

        stats = {}
        for c in CELLS:
            yf = ys[c][seq_fit]
            yf = yf[np.isfinite(yf)]
            mu = float(yf.mean()) if yf.size else 0.0
            sd = float(yf.std()) if yf.size > 1 and yf.std() > 1e-6 else 1.0
            stats[c] = (mu, sd)

        def _build_stacked(seq_idx: np.ndarray) -> tuple[pd.DataFrame, np.ndarray]:
            xs, y_list = [], []
            for ci, c in enumerate(CELLS):
                y_sub = ys[c][seq_idx]
                m = np.isfinite(y_sub)
                if not m.any():
                    continue
                idx_m = seq_idx[m]
                Xc = X.iloc[idx_m].copy()
                for cj, col in enumerate(cell_cols):
                    Xc[col] = np.float32(1.0 if ci == cj else 0.0)
                xs.append(Xc)
                yv = y_sub[m]
                if standardize_y:
                    mu, sd = stats[c]
                    yv = (yv - mu) / sd
                y_list.append(yv)
            return pd.concat(xs, axis=0, ignore_index=True), np.concatenate(y_list)

        X_fit, y_fit = _build_stacked(seq_fit)
        X_stop, y_stop = _build_stacked(seq_stop)

        params = dict(
            BASE_PARAMS,
            seed=seed,
            bagging_seed=seed,
            feature_fraction_seed=seed,
            num_leaves=63,
            min_data_in_leaf=30,
        )
        model = lgb.train(
            params,
            lgb.Dataset(X_fit, label=y_fit),
            num_boost_round=N_ROUNDS,
            valid_sets=[lgb.Dataset(X_stop, label=y_stop)],
            callbacks=[lgb.early_stopping(EARLY_STOP, verbose=False)],
        )

        for ci, c in enumerate(CELLS):
            X_va = X.iloc[va].copy()
            for cj, col in enumerate(cell_cols):
                X_va[col] = np.float32(1.0 if ci == cj else 0.0)
            pred = model.predict(X_va, num_iteration=model.best_iteration)
            if standardize_y:
                mu, sd = stats[c]
                pred = pred * sd + mu
            oof[c][va] = pred

    return oof


def oof_shared_resid(
    X: pd.DataFrame,
    df: pd.DataFrame,
    folds,
    seed: int,
    n_inner_oof: int = 5,
) -> dict[str, np.ndarray]:
    """Shared per-sequence mean model + per-cell residual heads."""
    oof = {c: np.full(len(df), np.nan) for c in CELLS}
    rng = np.random.default_rng(seed)
    ys = {c: df[f"log2_{c}"].to_numpy(dtype=float) for c in CELLS}

    # Build per-sequence mean across all measured cells
    Y_mat = np.column_stack([ys[c] for c in CELLS])
    y_shared = np.nanmean(Y_mat, axis=1)
    shared_meas = np.isfinite(y_shared)

    for tr, va in folds:
        trm_s = tr[shared_meas[tr]]
        # Outer shared model -> predicts `va`
        m_sh = _fit_lgb_honest(X.iloc[trm_s], y_shared[trm_s], seed, rng)
        sh_va = m_sh.predict(X.iloc[va], num_iteration=m_sh.best_iteration)

        # Nested OOF shared predictions on `tr`
        sh_tr = np.full(len(tr), np.nan, dtype=np.float64)
        kf = KFold(n_splits=n_inner_oof, shuffle=True, random_state=seed)
        for in_tr_pos, in_va_pos in kf.split(tr):
            in_tr_idx = tr[in_tr_pos]
            in_tr_m = in_tr_idx[shared_meas[in_tr_idx]]
            in_va_idx = tr[in_va_pos]
            m_in = _fit_lgb_honest(X.iloc[in_tr_m], y_shared[in_tr_m], seed, rng)
            sh_tr[in_va_pos] = m_in.predict(X.iloc[in_va_idx], num_iteration=m_in.best_iteration)

        for c in CELLS:
            y = ys[c]
            tr_mask = np.isfinite(y[tr]) & np.isfinite(sh_tr)
            trm = tr[tr_mask]
            vam = va[np.isfinite(y[va])]
            if trm.size < 50 or vam.size == 0:
                continue
            resid_tr = y[trm] - sh_tr[tr_mask]
            m_res = _fit_lgb_honest(X.iloc[trm], resid_tr, seed, rng)
            oof[c][va] = sh_va + m_res.predict(X.iloc[va], num_iteration=m_res.best_iteration)

    return oof


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", required=True,
                    choices=("oof_feat", "pooled_mt", "pooled_mt_std", "shared_resid"))
    ap.add_argument("--anchor", default="hepa", choices=CELLS)
    ap.add_argument("--protocols", nargs="+", default=["cluster", "family"],
                    choices=list(PROTOCOLS))
    ap.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    ap.add_argument("--motifs", action="store_true",
                    help="append Tier-A motifs (+16 cols)")
    ap.add_argument("--junction", action="store_true",
                    help="append 3'-end/junction block (+42 cols)")
    ap.add_argument("--save-prefix", default=None,
                    help="if set, saves OOFs as artifacts/oof_<prefix>_<proto>_seed<k>.npy")
    args = ap.parse_args()

    df = pd.read_csv("Data/WinOmicsHack_YP_IRES_train.tsv", sep="\t")
    truth = df[["guid"] + [f"log2_{c}" for c in CELLS]]
    X = build_augmented_features(
        df.sequence.tolist(),
        use_motifs=args.motifs,
        use_junction=args.junction,
        cache_tag="train",
    )

    t0 = time.time()
    for pname in args.protocols:
        folds = load_folds(protocol=pname, guids=df.guid.to_numpy())
        print(f"\n{'=' * 72}\nMODE {args.mode} | PROTOCOL {pname}\n{'=' * 72}", flush=True)
        pb = {k: [] for k in ("block1", "block2", "block3", "block4", "total")}
        rhos = {c: [] for c in CELLS}
        b1c = {c: [] for c in CELLS}

        for seed in args.seeds:
            if args.mode == "oof_feat":
                oof = oof_coupled_feat(X, df, folds, seed, anchor=args.anchor)
            elif args.mode == "pooled_mt":
                oof = oof_pooled_mt(X, df, folds, seed, standardize_y=False)
            elif args.mode == "pooled_mt_std":
                oof = oof_pooled_mt(X, df, folds, seed, standardize_y=True)
            else:
                oof = oof_shared_resid(X, df, folds, seed)

            r = score(as_submission(df, oof), truth)
            for k in pb:
                pb[k].append(r[k])
            for c in CELLS:
                rhos[c].append(r["per_cell"][c]["spearman_active"])
                b1c[c].append(r["per_cell"][c]["block1"])
            if args.save_prefix:
                save_oof(f"artifacts/oof_{args.save_prefix}_{pname}_seed{seed}.npy", oof, len(df))
            print(f"  seed {seed}:  B1 {r['block1']:5.2f}  B2 {r['block2']:5.2f}  "
                  f"B3 {r['block3']:5.2f}  B4 {r['block4']:5.2f}  total {r['total']:6.2f}  "
                  f"[rho: " + " ".join(f"{c}={r['per_cell'][c]['spearman_active']:+.3f}" for c in CELLS) + "]",
                  flush=True)

        tot = np.array(pb["total"])
        print(f"\n{pname + '-CV:':12s} "
              f"B1 {np.mean(pb['block1']):5.2f}  B2 {np.mean(pb['block2']):5.2f}  "
              f"B3 {np.mean(pb['block3']):5.2f}  B4 {np.mean(pb['block4']):5.2f}  "
              f"total {tot.mean():6.2f}  ({len(args.seeds)} seeds, +/-{tot.std():.2f})")
        for c in CELLS:
            print(f"  {c:7s}: B1 {np.mean(b1c[c]):5.2f}  rho_act {np.mean(rhos[c]):+.3f}+/-{np.std(rhos[c]):.3f}")

    print(f"\nDone in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
