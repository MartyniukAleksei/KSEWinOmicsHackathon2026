"""Fit the shipped model on the whole training set and serialise it.

What `predict.py` needs on disk, and what this script writes:

  artifacts/final/<cell>_reg_full.txt   variant A: full-range log2 regressor
  artifacts/final/<cell>_clf.txt        variant G stage 1: P(active)
  artifacts/final/<cell>_reg_act.txt    variant G stage 2: magnitude on actives
  artifacts/final/calibration.json      lambda, nu_shared, nu_cell, s, kappa, pi,
                                        the training mean of g per cell, the
                                        feature column order and the seed

Why a cross-validation pass runs here at all: LightGBM needs a round count, the
blend needs lambda / nu, and the calibration needs s. All four are properties of
out-of-fold behaviour, so they cannot be read off a model fitted on everything.
The pass produces them, then every model is refitted on all measured rows at the
mean best iteration, scaled by n_folds/(n_folds-1) because the final fit sees
more data per model than a fold fit did.

Run: .venv/bin/python src/fit_final.py
"""

from __future__ import annotations

import json
import os
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, "src")
from block3 import block3_points, rmse_at  # noqa: E402
from config import CELLS, KAPPA, R_HI, cluster_folds  # noqa: E402
from features import build_features  # noqa: E402
from scoring import score  # noqa: E402

SEED = 42
OUT_DIR = "artifacts/final"
TRAIN_TSV = "Data/WinOmicsHack_YP_IRES_train.tsv"

REG_FULL_PARAMS = dict(
    objective="regression", metric="rmse", learning_rate=0.03,
    num_leaves=31, min_data_in_leaf=20, feature_fraction=0.3,
    bagging_fraction=0.8, bagging_freq=1, lambda_l2=5.0,
    verbosity=-1, num_threads=8, seed=SEED,
)
CLF_PARAMS = dict(
    objective="binary", metric="auc", learning_rate=0.03, num_leaves=31,
    min_data_in_leaf=20, feature_fraction=0.3, bagging_fraction=0.8,
    bagging_freq=1, lambda_l2=5.0, verbosity=-1, num_threads=8, seed=SEED,
)
REG_ACT_PARAMS = dict(
    objective="regression", metric="rmse", learning_rate=0.02, num_leaves=7,
    min_data_in_leaf=15, feature_fraction=0.2, bagging_fraction=0.7,
    bagging_freq=1, lambda_l2=20.0, verbosity=-1, num_threads=8, seed=SEED,
)
N_ROUNDS = 3000
EARLY_STOP = 100

LAMBDA_GRID = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0]
NU_SHARED_GRID = [0.0, 0.5, 1.0, 1.5]
NU_CELL_GRID = [0.0, 0.2, 0.4, 0.6]
S_GRID = [round(x, 2) for x in np.arange(0.05, 1.01, 0.05)]


# --------------------------------------------------------------- CV pass

def _train(params, X, y, tr, va, label=None):
    yy = y if label is None else label
    dtr = lgb.Dataset(X.iloc[tr], label=yy[tr])
    dva = lgb.Dataset(X.iloc[va], label=yy[va])
    m = lgb.train(params, dtr, num_boost_round=N_ROUNDS, valid_sets=[dva],
                  callbacks=[lgb.early_stopping(EARLY_STOP, verbose=False)])
    return m


def cv_pass(X: pd.DataFrame, df: pd.DataFrame):
    """Out-of-fold predictions for all three stages, plus best iterations."""
    folds = cluster_folds(df)
    n = len(df)
    oof = {k: {c: np.full(n, np.nan) for c in CELLS}
           for k in ("reg_full", "clf_logit", "reg_act")}
    rounds = {k: {c: [] for c in CELLS} for k in ("reg_full", "clf", "reg_act")}

    for c in CELLS:
        y = df[f"log2_{c}"].to_numpy(dtype=float)
        measured = np.isfinite(y)
        label = (y > 0).astype(int)

        for tr, va in folds:
            tr_m, va_m = tr[measured[tr]], va[measured[va]]

            m = _train(REG_FULL_PARAMS, X, y, tr_m, va_m)
            oof["reg_full"][c][va] = m.predict(X.iloc[va],
                                               num_iteration=m.best_iteration)
            rounds["reg_full"][c].append(m.best_iteration)

            m = _train(CLF_PARAMS, X, y, tr_m, va_m, label=label)
            p = np.clip(m.predict(X.iloc[va], num_iteration=m.best_iteration),
                        1e-6, 1 - 1e-6)
            oof["clf_logit"][c][va] = np.log(p / (1 - p))
            rounds["clf"][c].append(m.best_iteration)

            tr_a = tr_m[label[tr_m] == 1]
            va_a = va_m[label[va_m] == 1]
            if len(tr_a) < 30 or len(va_a) < 5:
                oof["reg_act"][c][va] = KAPPA[c]
                continue
            m = _train(REG_ACT_PARAMS, X, y, tr_a, va_a)
            oof["reg_act"][c][va] = m.predict(X.iloc[va],
                                              num_iteration=m.best_iteration)
            rounds["reg_act"][c].append(m.best_iteration)
        print(f"  {c:7s} cv done")
    return oof, rounds, folds


# ------------------------------------------------------- blend + calibrate

def compose(oof, lam, nu_shared, nu_cell, mean_g=None):
    """The exact composition predict.py applies, in log2 units."""
    g = {c: oof["reg_act"][c] + lam * oof["clf_logit"][c] for c in CELLS}
    if mean_g is None:
        mean_g = {c: float(np.nanmean(g[c])) for c in CELLS}
    gc = {c: g[c] - mean_g[c] for c in CELLS}
    shared = sum(gc[c] for c in CELLS) / len(CELLS)
    y = {c: oof["reg_full"][c] + nu_shared * shared + nu_cell * (gc[c] - shared)
         for c in CELLS}
    return y, mean_g


def calibrate(y: dict, pi: dict, s: float) -> dict:
    out = {}
    for c in CELLS:
        thr = np.quantile(y[c], 1 - pi[c])
        m = y[c] >= thr
        centre = float(y[c][m].mean()) if m.any() else float(y[c].mean())
        out[c] = KAPPA[c] + s * (y[c] - centre)
    return out


def as_submission(df, yhat):
    out = df[["guid"]].copy()
    for c in CELLS:
        out[f"rel_{c}"] = np.power(2.0, np.clip(yhat[c], -30, 30))
    return out


def rho_act(df, yhat):
    from scipy.stats import spearmanr
    r = {}
    for c in CELLS:
        y = df[f"log2_{c}"].to_numpy(dtype=float)
        m = np.isfinite(y) & (y > 0)
        r[c] = float(spearmanr(yhat[c][m], y[m]).statistic)
    return r


def projected_total(df, yhat, truth):
    r = score(as_submission(df, yhat), truth)
    b3 = sum(block3_points(rmse_at(v, R_HI[c]), R_HI[c])
             for c, v in rho_act(df, yhat).items())
    return r, b3, r["block1"] + r["block2"] + r["block4"] + b3


# ------------------------------------------------------------- final fit

def refit(X, df, rounds, n_folds: int):
    os.makedirs(OUT_DIR, exist_ok=True)
    scale = n_folds / (n_folds - 1)
    sizes = {}
    for c in CELLS:
        y = df[f"log2_{c}"].to_numpy(dtype=float)
        measured = np.isfinite(y)
        label = (y > 0).astype(int)
        idx = np.where(measured)[0]
        act = idx[label[idx] == 1]

        jobs = [
            (f"{c}_reg_full", REG_FULL_PARAMS, idx, y, rounds["reg_full"][c]),
            (f"{c}_clf", CLF_PARAMS, idx, label.astype(float), rounds["clf"][c]),
            (f"{c}_reg_act", REG_ACT_PARAMS, act, y, rounds["reg_act"][c]),
        ]
        for name, params, rows, target, best in jobs:
            nr = max(50, int(round(float(np.mean(best)) * scale))) if best else 300
            d = lgb.Dataset(X.iloc[rows], label=target[rows])
            m = lgb.train(params, d, num_boost_round=nr)
            path = f"{OUT_DIR}/{name}.txt"
            m.save_model(path)
            sizes[name] = (nr, len(rows), os.path.getsize(path) / 1e6)
        print(f"  {c:7s} refit done")
    return sizes


def main() -> None:
    t0 = time.time()
    df = pd.read_csv(TRAIN_TSV, sep="\t")
    truth = df[["guid"] + [f"log2_{c}" for c in CELLS]]

    print("Building features ...")
    X = build_features(df.sequence.tolist(), use_structure=True,
                       do_pf=True, cache_tag="train")

    print("\nCross-validation pass (cluster protocol, seed 42) ...")
    oof, rounds, folds = cv_pass(X, df)

    pi = {}
    for c in CELLS:
        y = df[f"log2_{c}"].to_numpy(dtype=float)
        pi[c] = float((y[np.isfinite(y)] > 0).mean())

    print("\n" + "=" * 72)
    print("TUNING lambda, nu_shared, nu_cell on out-of-fold predictions")
    print("=" * 72)
    best = None
    for lam in LAMBDA_GRID:
        for ns in NU_SHARED_GRID:
            for nc in NU_CELL_GRID:
                y, _ = compose(oof, lam, ns, nc)
                _, _, tot = projected_total(df, y, truth)
                if best is None or tot > best[0]:
                    best = (tot, lam, ns, nc)
    tot, lam, nu_shared, nu_cell = best
    print(f"  lambda={lam}  nu_shared={nu_shared}  nu_cell={nu_cell}"
          f"  -> projected {tot:.2f} / 75")

    y, mean_g = compose(oof, lam, nu_shared, nu_cell)
    r, b3, _ = projected_total(df, y, truth)
    print(f"  measured  b1={r['block1']:.2f}  b2={r['block2']:.2f}  "
          f"b4={r['block4']:.2f}   projected b3={b3:.2f}")
    print(f"  rho on actives: " + "  ".join(
        f"{c}={v:.3f}" for c, v in rho_act(df, y).items()))

    print("\nTuning the shared calibration scale s ...")
    best_s = None
    for s in S_GRID:
        cal = calibrate(y, pi, s)
        b3s = sum(block3_points(rmse_at(v, R_HI[c]), R_HI[c])
                  for c, v in rho_act(df, cal).items())
        if best_s is None or b3s > best_s[0]:
            best_s = (b3s, s)
    b3s, s = best_s
    print(f"  s={s}  -> block 3 projected {b3s:.2f} / 15")

    print("\nRefitting on all measured rows ...")
    sizes = refit(X, df, rounds, len(folds))

    meta = {
        "seed": SEED,
        "cells": list(CELLS),
        "lambda": lam,
        "nu_shared": nu_shared,
        "nu_cell": nu_cell,
        "s": s,
        "kappa": {c: KAPPA[c] for c in CELLS},
        "pi": pi,
        "mean_g": mean_g,
        "features": list(X.columns),
        "n_features": int(X.shape[1]),
        "cv": {
            "protocol": "cluster", "n_folds": len(folds),
            "block1": round(r["block1"], 3), "block2": round(r["block2"], 3),
            "block4": round(r["block4"], 3), "block3_projected": round(b3s, 3),
            "rho_actives": {c: round(v, 4) for c, v in rho_act(df, y).items()},
        },
        "rounds_cv_mean": {
            stage: {c: int(round(float(np.mean(v)))) if v else None
                    for c, v in per_cell.items()}
            for stage, per_cell in rounds.items()
        },
        "model_files": {k: {"rounds": v[0], "n_train": v[1], "mb": round(v[2], 2)}
                        for k, v in sizes.items()},
    }
    with open(f"{OUT_DIR}/calibration.json", "w") as fh:
        json.dump(meta, fh, indent=2)

    total_mb = sum(v[2] for v in sizes.values())
    print(f"\nWrote {OUT_DIR}/calibration.json and {len(sizes)} boosters, "
          f"{total_mb:.1f} MB total")
    print(f"Elapsed {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
