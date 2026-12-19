"""Variant A baseline: sequence features + LightGBM, scored with our scorer replica.

Out-of-fold predictions over the training table stand in for the benchmark.
Caveat: pi_c and the R_hi caps were set on the real benchmark, whose active
fraction and spread differ, so the absolute total here is indicative, not exact.

Run: .venv/bin/python src/baseline.py
"""

from __future__ import annotations

import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

sys.path.insert(0, "src")
from features import build_features  # noqa: E402
from scoring import CELLS, KAPPA, score  # noqa: E402

N_FOLDS = 5
SEED = 42

PARAMS = dict(
    objective="regression", metric="rmse", learning_rate=0.03,
    num_leaves=31, min_data_in_leaf=20, feature_fraction=0.3,
    bagging_fraction=0.8, bagging_freq=1, lambda_l2=5.0,
    verbosity=-1, num_threads=8, seed=SEED,
)
N_ROUNDS = 1500
EARLY_STOP = 100


def oof_predictions(X: pd.DataFrame, df: pd.DataFrame, groups: np.ndarray):
    """Grouped out-of-fold log2 predictions for each cell type."""
    gkf = GroupKFold(n_splits=N_FOLDS)
    folds = list(gkf.split(X, groups=groups))
    oof = {c: np.full(len(df), np.nan) for c in CELLS}
    importance = {}

    for c in CELLS:
        y = df[f"log2_{c}"].to_numpy(dtype=float)
        measured = np.isfinite(y)
        gains = np.zeros(X.shape[1])
        for k, (tr, va) in enumerate(folds):
            tr_m = tr[measured[tr]]
            va_all = va
            dtr = lgb.Dataset(X.iloc[tr_m], label=y[tr_m])
            va_m = va[measured[va]]
            dva = lgb.Dataset(X.iloc[va_m], label=y[va_m])
            model = lgb.train(
                PARAMS, dtr, num_boost_round=N_ROUNDS, valid_sets=[dva],
                callbacks=[lgb.early_stopping(EARLY_STOP, verbose=False)],
            )
            oof[c][va_all] = model.predict(X.iloc[va_all],
                                           num_iteration=model.best_iteration)
            gains += model.feature_importance("gain")
        importance[c] = pd.Series(gains, index=X.columns).sort_values(ascending=False)
        print(f"  {c:7s} done")
    return oof, importance


def as_submission(df: pd.DataFrame, yhat: dict) -> pd.DataFrame:
    out = df[["guid"]].copy()
    for c in CELLS:
        out[f"rel_{c}"] = np.power(2.0, np.clip(yhat[c], -30, 30))
    return out


def shrink(yhat: dict, alpha: float) -> dict:
    """Pull predictions toward the per-cell constant kappa. alpha=1 keeps the model."""
    return {c: KAPPA[c] + alpha * (yhat[c] - KAPPA[c]) for c in CELLS}


def main() -> None:
    t0 = time.time()
    df = pd.read_csv("Data/WinOmicsHack_YP_IRES_train.tsv", sep="\t")
    truth = df[["guid"] + [f"log2_{c}" for c in CELLS]]

    print("Building features ...")
    X = build_features(df.sequence.tolist(), use_structure=True,
                       do_pf=True, cache_tag="train")
    groups = df.cluster.to_numpy()

    print(f"\nTraining LightGBM, {N_FOLDS}-fold GroupKFold by cluster ...")
    oof, importance = oof_predictions(X, df, groups)

    print("\n" + "=" * 70)
    print("VARIANT A — independent per-cell LightGBM on sequence features")
    print("=" * 70)
    res = score(as_submission(df, oof), truth, verbose=True)

    print("\nPer-cell detail:")
    for c in CELLS:
        d = res["per_cell"][c]
        print(f"  {c:7s} AP={d['average_precision']:.3f} (pi={d['pi']:.3f}) "
              f"rho_act={d['spearman_active']:.3f} RMSE_act={d['rmse_active']:.3f} "
              f"| b1={d['block1']:.2f} b2={d['block2']:.2f} b3={d['block3']:.2f}")
    print("\nPer-pair delta Spearman (block 4):")
    for k, v in res["per_pair"].items():
        print(f"  {k:14s} rho={v['spearman']:+.3f}  n={v['n']}")

    print("\n" + "=" * 70)
    print("SHRINKAGE TOWARD KAPPA — effect on block 3 (ranks are unchanged)")
    print("=" * 70)
    print(f"{'alpha':>6} {'block1':>8} {'block2':>8} {'block3':>8} {'block4':>8} {'total':>8}")
    best = (None, -1.0)
    for alpha in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.85, 1.0]:
        r = score(as_submission(df, shrink(oof, alpha)), truth)
        print(f"{alpha:6.2f} {r['block1']:8.3f} {r['block2']:8.3f} "
              f"{r['block3']:8.3f} {r['block4']:8.3f} {r['total']:8.3f}")
        if r["total"] > best[1]:
            best = (alpha, r["total"])
    print(f"\nbest alpha = {best[0]} -> {best[1]:.3f} / 75")

    print("\n" + "=" * 70)
    print("TOP 15 FEATURES BY GAIN")
    print("=" * 70)
    for c in CELLS:
        print(f"\n{c}:")
        print(importance[c].head(15).to_string())

    np.save("artifacts/oof_variantA.npy",
            np.vstack([oof[c] for c in CELLS]))
    print(f"\nElapsed {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
