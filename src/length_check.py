"""Does the model know anything beyond sequence length?

Three tests:
  1. retrain variant A with the length features removed
  2. measure the model's signal WITHIN narrow length strata, where length is
     almost constant and therefore cannot be doing the work
  3. same for a length-only model, as the control

Run: .venv/bin/python src/length_check.py
"""

from __future__ import annotations

import sys

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.model_selection import GroupKFold

sys.path.insert(0, "src")
from features import build_features  # noqa: E402
from scoring import CELLS, score  # noqa: E402

N_FOLDS = 5
SEED = 42
PARAMS = dict(
    objective="regression", metric="rmse", learning_rate=0.03, num_leaves=31,
    min_data_in_leaf=20, feature_fraction=0.3, bagging_fraction=0.8,
    bagging_freq=1, lambda_l2=5.0, verbosity=-1, num_threads=8, seed=SEED,
)
LENGTH_FEATURES = ["length", "log_length"]


def oof_for(X: pd.DataFrame, df: pd.DataFrame, folds) -> dict:
    oof = {c: np.full(len(df), np.nan) for c in CELLS}
    for c in CELLS:
        y = df[f"log2_{c}"].to_numpy(dtype=float)
        measured = np.isfinite(y)
        for tr, va in folds:
            trm = tr[measured[tr]]
            vam = va[measured[va]]
            model = lgb.train(
                PARAMS, lgb.Dataset(X.iloc[trm], label=y[trm]),
                num_boost_round=1500,
                valid_sets=[lgb.Dataset(X.iloc[vam], label=y[vam])],
                callbacks=[lgb.early_stopping(100, verbose=False)])
            oof[c][va] = model.predict(X.iloc[va], num_iteration=model.best_iteration)
    return oof


def as_submission(df, yhat):
    out = df[["guid"]].copy()
    for c in CELLS:
        out[f"rel_{c}"] = np.power(2.0, np.clip(yhat[c], -30, 30))
    return out


def within_strata(df: pd.DataFrame, yhat: dict, n_bins: int = 6) -> pd.DataFrame:
    """Spearman of prediction vs truth inside narrow length bins."""
    edges = np.quantile(df.length, np.linspace(0, 1, n_bins + 1))
    edges[-1] += 1
    rows = []
    for i in range(n_bins):
        m0 = (df.length >= edges[i]) & (df.length < edges[i + 1])
        row = {"bin": f"{int(edges[i])}-{int(edges[i+1])}", "n": int(m0.sum())}
        for c in CELLS:
            y = df[f"log2_{c}"].to_numpy(dtype=float)
            m = m0.to_numpy() & np.isfinite(y)
            if m.sum() < 20 or np.ptp(y[m]) == 0:
                row[c] = np.nan
                continue
            row[c] = round(float(spearmanr(yhat[c][m], y[m]).statistic), 3)
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    df = pd.read_csv("Data/WinOmicsHack_YP_IRES_train.tsv", sep="\t")
    truth = df[["guid"] + [f"log2_{c}" for c in CELLS]]
    X = build_features(df.sequence.tolist(), use_structure=True,
                       do_pf=True, cache_tag="train")
    folds = list(GroupKFold(n_splits=N_FOLDS).split(X, groups=df.cluster.to_numpy()))

    print("\n" + "=" * 72)
    print("TEST 1 — retrain with the length features removed")
    print("=" * 72)
    X_nolen = X.drop(columns=[c for c in LENGTH_FEATURES if c in X.columns])
    print(f"features: {X.shape[1]} -> {X_nolen.shape[1]}")
    oof_nolen = oof_for(X_nolen, df, folds)
    r_nolen = score(as_submission(df, oof_nolen), truth)

    oof_a = np.load("artifacts/oof_variantA.npy")
    y_a = {c: oof_a[i] for i, c in enumerate(CELLS)}
    r_a = score(as_submission(df, y_a), truth)

    rows = [
        {"model": "A with length", **{f"block{i}": round(r_a[f"block{i}"], 2)
                                      for i in (1, 2, 3, 4)},
         "total": round(r_a["total"], 2)},
        {"model": "A without length", **{f"block{i}": round(r_nolen[f"block{i}"], 2)
                                         for i in (1, 2, 3, 4)},
         "total": round(r_nolen["total"], 2)},
    ]
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"\ncost of removing length: {r_nolen['total'] - r_a['total']:+.2f}")
    print("length-only model scored 29.75 for reference")

    print("\n" + "=" * 72)
    print("TEST 2 — Spearman inside narrow length strata (length nearly constant)")
    print("=" * 72)
    print("\nvariant A (with length):")
    print(within_strata(df, y_a).to_string(index=False))
    print("\nvariant A without length:")
    print(within_strata(df, oof_nolen).to_string(index=False))

    print("\n" + "=" * 72)
    print("TEST 3 — control: a length-only model inside the same strata")
    print("=" * 72)
    Xl = X[["length"]]
    oof_len = oof_for(Xl, df, folds)
    print(within_strata(df, oof_len).to_string(index=False))
    print("\nIf the length-only control is ~0 inside strata while the full model is")
    print("clearly positive, the full model carries real sequence signal.")

    np.save("artifacts/oof_nolength.npy",
            np.vstack([oof_nolen[c] for c in CELLS]))
    print("\nSaved artifacts/oof_nolength.npy")


if __name__ == "__main__":
    main()
