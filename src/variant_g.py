"""Variant G: two-stage model.

Why two stages. Blocks 1 and 2 measure different things on different subsets but
are served by one submitted number:

  block 1  ranks ALL benchmark rows        -> wants P(active | sequence)
  block 2  ranks ONLY the true actives     -> wants magnitude among actives

A single regressor trained on everything optimises neither: with 88 % inactives it
learns to separate active from inactive and leaves the actives bunched in the tail.
Variant A measured rho on actives of only 0.196 / 0.309 / 0.467.

Merge rule, kept in log2 units so block 4 deltas stay meaningful:

    y_hat_c = y_act_c + lambda * logit(P_c)

  y_act_c  regressor trained ONLY on actives, predicts for every row
  P_c      classifier of activity
  lambda   shared across cell types, tuned on CV with the real scorer

lambda -> 0 favours block 2, lambda -> inf favours block 1.

Run: .venv/bin/python src/variant_g.py
"""

from __future__ import annotations

import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

sys.path.insert(0, "src")
from block3 import block3_points, rmse_at  # noqa: E402
from features import build_features  # noqa: E402
from scoring import CELLS, KAPPA, R_HI, score  # noqa: E402

N_FOLDS = 5
SEED = 42

CLF_PARAMS = dict(
    objective="binary", metric="auc", learning_rate=0.03, num_leaves=31,
    min_data_in_leaf=20, feature_fraction=0.3, bagging_fraction=0.8,
    bagging_freq=1, lambda_l2=5.0, verbosity=-1, num_threads=8, seed=SEED,
)
# The active-only models see as few as ~165 rows per fold (mtubes), so they are
# regularised harder than the variant A regressor.
REG_PARAMS = dict(
    objective="regression", metric="rmse", learning_rate=0.02, num_leaves=7,
    min_data_in_leaf=15, feature_fraction=0.2, bagging_fraction=0.7,
    bagging_freq=1, lambda_l2=20.0, verbosity=-1, num_threads=8, seed=SEED,
)
N_ROUNDS = 3000
EARLY_STOP = 100


def two_stage_oof(X: pd.DataFrame, df: pd.DataFrame, groups: np.ndarray):
    """Out-of-fold logit P(active) and active-only magnitude, per cell type."""
    folds = list(GroupKFold(n_splits=N_FOLDS).split(X, groups=groups))
    logit_p = {c: np.full(len(df), np.nan) for c in CELLS}
    y_act = {c: np.full(len(df), np.nan) for c in CELLS}

    for c in CELLS:
        y = df[f"log2_{c}"].to_numpy(dtype=float)
        measured = np.isfinite(y)
        label = (y > 0).astype(int)

        for tr, va in folds:
            tr_m = tr[measured[tr]]
            va_m = va[measured[va]]

            # Stage 1: activity classifier, trained on every measured row.
            dtr = lgb.Dataset(X.iloc[tr_m], label=label[tr_m])
            dva = lgb.Dataset(X.iloc[va_m], label=label[va_m])
            clf = lgb.train(CLF_PARAMS, dtr, num_boost_round=N_ROUNDS,
                            valid_sets=[dva],
                            callbacks=[lgb.early_stopping(EARLY_STOP, verbose=False)])
            p = clf.predict(X.iloc[va], num_iteration=clf.best_iteration)
            p = np.clip(p, 1e-6, 1 - 1e-6)
            logit_p[c][va] = np.log(p / (1 - p))

            # Stage 2: magnitude, trained ONLY on the actives of the training folds.
            tr_a = tr_m[label[tr_m] == 1]
            va_a = va_m[label[va_m] == 1]
            if len(tr_a) < 30 or len(va_a) < 5:
                y_act[c][va] = KAPPA[c]
                continue
            dtr_a = lgb.Dataset(X.iloc[tr_a], label=y[tr_a])
            dva_a = lgb.Dataset(X.iloc[va_a], label=y[va_a])
            reg = lgb.train(REG_PARAMS, dtr_a, num_boost_round=N_ROUNDS,
                            valid_sets=[dva_a],
                            callbacks=[lgb.early_stopping(EARLY_STOP, verbose=False)])
            y_act[c][va] = reg.predict(X.iloc[va], num_iteration=reg.best_iteration)
        print(f"  {c:7s} done")
    return logit_p, y_act


def merge(y_act: dict, logit_p: dict, lam: float) -> dict:
    return {c: y_act[c] + lam * logit_p[c] for c in CELLS}


def as_submission(df: pd.DataFrame, yhat: dict) -> pd.DataFrame:
    out = df[["guid"]].copy()
    for c in CELLS:
        out[f"rel_{c}"] = np.power(2.0, np.clip(yhat[c], -30, 30))
    return out


def rho_actives(df: pd.DataFrame, yhat: dict) -> dict:
    from scipy.stats import spearmanr
    out = {}
    for c in CELLS:
        y = df[f"log2_{c}"].to_numpy(dtype=float)
        m = np.isfinite(y) & (y > 0)
        out[c] = float(spearmanr(yhat[c][m], y[m]).statistic)
    return out


def projected_block3(rho: dict) -> float:
    return sum(block3_points(rmse_at(rho[c], R_HI[c]), R_HI[c]) for c in CELLS)


def main() -> None:
    t0 = time.time()
    df = pd.read_csv("Data/WinOmicsHack_YP_IRES_train.tsv", sep="\t")
    truth = df[["guid"] + [f"log2_{c}" for c in CELLS]]

    print("Building features (cached) ...")
    X = build_features(df.sequence.tolist(), use_structure=True,
                       do_pf=True, cache_tag="train")

    print(f"\nTwo-stage training, {N_FOLDS}-fold GroupKFold by cluster ...")
    logit_p, y_act = two_stage_oof(X, df, df.cluster.to_numpy())

    print("\n" + "=" * 78)
    print("LAMBDA SWEEP — one merged score, scored with the official formulas")
    print("=" * 78)
    print(f"{'lambda':>8} {'b1':>7} {'b2':>7} {'b3':>7} {'b4':>7} {'total':>8} "
          f"{'rho_mt':>7} {'rho_tc':>7} {'rho_hp':>7} {'b3proj':>7}")

    best = None
    for lam in [0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0]:
        yh = merge(y_act, logit_p, lam)
        r = score(as_submission(df, yh), truth)
        rho = rho_actives(df, yh)
        b3p = projected_block3(rho)
        # Ranking total: blocks 1, 2, 4 measured + block 3 projected after calibration.
        total_proj = r["block1"] + r["block2"] + r["block4"] + b3p
        print(f"{lam:8.2f} {r['block1']:7.2f} {r['block2']:7.2f} {r['block3']:7.2f} "
              f"{r['block4']:7.2f} {r['total']:8.2f} {rho['mtubes']:7.3f} "
              f"{rho['tcell']:7.3f} {rho['hepa']:7.3f} {b3p:7.2f}")
        if best is None or total_proj > best[1]:
            best = (lam, total_proj, r, rho, b3p)

    lam, total_proj, r, rho, b3p = best
    print(f"\nbest lambda = {lam}")

    print("\n" + "=" * 78)
    print("COMPARISON WITH VARIANT A")
    print("=" * 78)
    oof_a = np.load("artifacts/oof_variantA.npy")
    yh_a = {c: oof_a[i] for i, c in enumerate(CELLS)}
    ra = score(as_submission(df, yh_a), truth)
    rho_a = rho_actives(df, yh_a)
    b3p_a = projected_block3(rho_a)

    rows = []
    for name, rr, rh, b3 in (("A single regressor", ra, rho_a, b3p_a),
                             (f"G two-stage (lam={lam})", r, rho, b3p)):
        rows.append({
            "model": name,
            "block1": round(rr["block1"], 2),
            "block2": round(rr["block2"], 2),
            "block4": round(rr["block4"], 2),
            "measured": round(rr["total"], 2),
            "rho_act_mean": round(float(np.mean(list(rh.values()))), 3),
            "block3_proj": round(b3, 2),
            "total_proj": round(rr["block1"] + rr["block2"] + rr["block4"] + b3, 2),
        })
    print(pd.DataFrame(rows).to_string(index=False))

    yh = merge(y_act, logit_p, lam)
    np.save("artifacts/oof_variantG.npy", np.vstack([yh[c] for c in CELLS]))
    print("\nSaved artifacts/oof_variantG.npy")
    print(f"Elapsed {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
