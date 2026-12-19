"""M-C step 1, the measurement: do frozen RNA-FM embeddings add anything?

Lane S4. Builds OOF predictions for several feature sets under both the
`cluster` and the `family` protocol from `artifacts/folds.npz`, scores them with
`src/scoring.py`, and prints the full score plus the quantity that actually
matters — Spearman among the TRUE actives, per cell type.

Feature sets:
  A            the 2117 branch-A features, reproduced as the reference
  last         ridge on the mean of the last RNA-FM layer
  midlate      ridge on the mean of the mid-late third of layers
  A+last       LightGBM on branch A concatenated with `last`
  A+midlate    LightGBM on branch A concatenated with `midlate`
  A+both       LightGBM on branch A concatenated with both poolings
  A+pca64      LightGBM on branch A plus 64 PCA components of both poolings.
               With feature_fraction 0.3 and 2117 existing columns, 1280 dense
               embedding columns are each sampled rarely; compressing them first
               gives the embeddings a fair shot at being chosen. The PCA basis is
               fit on all 1686 rows, which is transductive — unsupervised, no
               target involved, but it is not a clean held-out number. It exists
               as a sensitivity check on the concatenation result, not as a
               headline.

Nothing here reads family / taxonomy / organism / cluster / log2_* / active_* as
an input. Seed 42 throughout.

Each (protocol, set) result is appended to `--results` as soon as it is scored,
and a restart skips the pairs already in that file, so the hour of LightGBM this
costs survives an interrupted session. Run it detached:

    .venv/bin/python work/gpu/detach.py artifacts/eval_embed.log \\
      .venv/bin/python -u work/gpu/eval_embed.py --emb artifacts/embed --save-oof

Run:  .venv/bin/python work/gpu/eval_embed.py --emb artifacts/embed
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, "src")
from config import CELLS  # noqa: E402
from cv import load_folds, save_oof  # noqa: E402
from features import build_features  # noqa: E402
from scoring import score  # noqa: E402

SEED = 42
TRAIN_TSV = "Data/WinOmicsHack_YP_IRES_train.tsv"

LGB_PARAMS = dict(
    objective="regression", metric="rmse", learning_rate=0.03, num_leaves=31,
    min_data_in_leaf=20, feature_fraction=0.3, bagging_fraction=0.8,
    bagging_freq=1, lambda_l2=5.0, verbosity=-1, num_threads=8,
)
N_ROUNDS = 1500
EARLY_STOP = 100


def oof_lgb(X: np.ndarray, df: pd.DataFrame, folds, seed: int = SEED) -> dict:
    params = dict(LGB_PARAMS, seed=seed, bagging_seed=seed, feature_fraction_seed=seed)
    oof = {c: np.full(len(df), np.nan) for c in CELLS}
    for c in CELLS:
        y = df[f"log2_{c}"].to_numpy(dtype=float)
        measured = np.isfinite(y)
        for tr, va in folds:
            trm, vam = tr[measured[tr]], va[measured[va]]
            if trm.size < 50 or vam.size == 0:
                continue
            valid = [lgb.Dataset(X[vam], label=y[vam])] if vam.size > 10 else None
            m = lgb.train(params, lgb.Dataset(X[trm], label=y[trm]),
                          num_boost_round=N_ROUNDS, valid_sets=valid,
                          callbacks=[lgb.early_stopping(EARLY_STOP, verbose=False)]
                          if valid else None)
            oof[c][va] = m.predict(X[va], num_iteration=m.best_iteration)
    return oof


def oof_ridge(X: np.ndarray, df: pd.DataFrame, folds) -> dict:
    """RidgeCV on standardised features. Alpha is chosen inside the training
    fold only, so the validation fold stays untouched."""
    alphas = np.logspace(0, 5, 12)
    oof = {c: np.full(len(df), np.nan) for c in CELLS}
    for c in CELLS:
        y = df[f"log2_{c}"].to_numpy(dtype=float)
        measured = np.isfinite(y)
        for tr, va in folds:
            trm = tr[measured[tr]]
            if trm.size < 50 or va.size == 0:
                continue
            sc = StandardScaler().fit(X[trm])
            m = RidgeCV(alphas=alphas).fit(sc.transform(X[trm]), y[trm])
            oof[c][va] = m.predict(sc.transform(X[va]))
    return oof


def _pca64(*blocks: np.ndarray, n: int = 64) -> np.ndarray:
    from sklearn.decomposition import PCA
    X = StandardScaler().fit_transform(np.hstack(blocks))
    return PCA(n_components=n, random_state=SEED).fit_transform(X).astype(np.float32)


def as_submission(df: pd.DataFrame, yhat: dict) -> pd.DataFrame:
    out = df[["guid"]].copy()
    for c in CELLS:
        v = yhat[c].copy()
        v[~np.isfinite(v)] = 0.0
        out[f"rel_{c}"] = np.power(2.0, np.clip(v, -30, 30))
    return out


def rho_actives(df: pd.DataFrame, yhat: dict) -> dict:
    """Spearman among the rows whose TRUE activity is positive. The number that
    governs 33 of the 75 points."""
    out = {}
    for c in CELLS:
        y = df[f"log2_{c}"].to_numpy(dtype=float)
        m = np.isfinite(y) & (y > 0) & np.isfinite(yhat[c])
        out[c] = (float(spearmanr(y[m], yhat[c][m]).statistic)
                  if m.sum() >= 2 else float("nan"))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--emb", default="artifacts/embed",
                    help="directory holding rnafm_last.npy and rnafm_midlate.npy")
    ap.add_argument("--protocols", nargs="+", default=["cluster", "family"])
    ap.add_argument("--sets", nargs="+", default=None)
    ap.add_argument("--save-oof", action="store_true",
                    help="write artifacts/oof_s4_<set>_<protocol>.npy")
    ap.add_argument("--results", default="artifacts/s4_mc_results.csv",
                    help="scores are appended here and reread on restart")
    ap.add_argument("--seeds", nargs="+", type=int, default=[SEED],
                    help="seeds to average the LightGBM sets over; ridge ignores it")
    args = ap.parse_args()

    prior = (pd.read_csv(args.results) if os.path.exists(args.results)
             else pd.DataFrame(columns=["protocol", "set", "seed"]))
    if "seed" not in prior.columns:            # results written before --seeds existed
        prior["seed"] = SEED
    already = set(zip(prior.protocol, prior["set"], prior.seed))
    if already:
        print(f"resuming: {len(already)} (protocol, set) pairs already in {args.results}")

    df = pd.read_csv(TRAIN_TSV, sep="\t")
    truth = df[["guid"] + [f"log2_{c}" for c in CELLS]]
    A = build_features(df.sequence.tolist(), use_structure=True,
                       do_pf=True, cache_tag="train").to_numpy(dtype=np.float32)
    last = np.load(f"{args.emb}/rnafm_last.npy")
    midl = np.load(f"{args.emb}/rnafm_midlate.npy")
    print(f"A {A.shape}  last {last.shape}  midlate {midl.shape}")

    recipes = {
        "A":          ("lgb",   A),
        "last":       ("ridge", last),
        "midlate":    ("ridge", midl),
        "A+last":     ("lgb",   np.hstack([A, last])),
        "A+midlate":  ("lgb",   np.hstack([A, midl])),
        "A+both":     ("lgb",   np.hstack([A, last, midl])),
        "A+pca64":    ("lgb",   np.hstack([A, _pca64(last, midl)])),
    }
    names = args.sets or list(recipes)

    rows = prior.to_dict("records")
    for pname in args.protocols:
        folds = load_folds(protocol=pname, guids=df.guid.to_numpy())
        print(f"\n{'=' * 78}\nPROTOCOL {pname}  ({len(folds)} folds, "
              f"sizes {[len(v) for _, v in folds]})\n{'=' * 78}", flush=True)
        for name in names:
          for seed in args.seeds:
            if (pname, name, seed) in already:
                print(f"  {name:11s} seed {seed} already measured, skipped", flush=True)
                continue
            kind, X = recipes[name]
            if kind == "ridge" and seed != args.seeds[0]:
                continue                       # RidgeCV is deterministic
            t0 = time.time()
            oof = (oof_lgb(X, df, folds, seed) if kind == "lgb"
                   else oof_ridge(X, df, folds))
            r = score(as_submission(df, oof), truth)
            rho = rho_actives(df, oof)
            rows.append(dict(protocol=pname, set=name, seed=seed,
                        **{k: r[k] for k in
                        ("block1", "block2", "block3", "block4", "total")},
                        **{f"rho_{c}": rho[c] for c in CELLS}))
            print(f"  {name:11s} s{seed} {kind:5s} {X.shape[1]:5d}f  "
                  f"B1 {r['block1']:5.2f} B2 {r['block2']:5.2f} "
                  f"B3 {r['block3']:5.2f} B4 {r['block4']:5.2f} "
                  f"TOTAL {r['total']:6.2f}   rho_act "
                  + " ".join(f"{c} {rho[c]:+.3f}" for c in CELLS)
                  + f"   [{time.time() - t0:.0f}s]", flush=True)
            if args.save_oof:
                tag = name.replace("+", "_")
                suffix = "" if seed == SEED else f"_seed{seed}"
                save_oof(f"artifacts/oof_s4_{tag}_{pname}{suffix}.npy", oof, len(df))
            pd.DataFrame(rows).to_csv(args.results, index=False)

    out = pd.DataFrame(rows)
    print(f"\n{'=' * 78}\nSUMMARY\n{'=' * 78}")
    print(out.to_string(index=False, float_format=lambda v: f"{v:7.3f}"))


if __name__ == "__main__":
    main()
