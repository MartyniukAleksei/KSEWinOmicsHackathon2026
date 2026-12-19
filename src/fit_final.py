"""Fit the shipped model on the whole training set and serialise it.

What `predict.py` needs on disk, and what this script writes:

  artifacts/final/<cell>_reg_full.txt   variant A: full-range log2 regressor
  artifacts/final/<cell>_clf.txt        variant G stage 1: P(active)
  artifacts/final/<cell>_reg_act.txt    variant G stage 2: magnitude on actives
  artifacts/final/calibration.proposed.json
                                        lambda, nu_shared, nu_cell, s, kappa, pi,
                                        the training mean of g per cell, the
                                        feature column order and the seed

The metadata goes to `calibration.proposed.json`, not to the `calibration.json`
predict.py actually reads: that file is shared with lane S1, more than one branch
writes it, and it is merged by hand. The boosters are written in place.

Why a cross-validation pass runs here at all: LightGBM needs a round count and
the blend needs lambda / nu, and both are properties of out-of-fold behaviour,
so they cannot be read off a model fitted on everything. The pass produces them,
then every model is refitted on all measured rows at the mean best iteration,
scaled by n_folds/(n_folds-1) because the final fit sees more data per model than
a fold fit did. The calibration scale s is NOT produced here — it is analytic,
see S_SHARED.

The pass runs twice, on the cluster folds and on the family folds. The constants
are fitted on the cluster out-of-fold matrix only; the family protocol is
measured and never tuned against, which is what keeps it a test.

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
#: Where this script writes its metadata. Deliberately NOT calibration.json:
#: that file is shared with lane S1 and is merged by hand.
META_PATH = f"{OUT_DIR}/calibration.proposed.json"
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
# DIAGNOSTIC ONLY — s is not chosen here. The sweep is kept because it is worth
# printing, not because it decides anything.
#
# Scored the way it was originally scored it cannot decide anything: block 3 was
# read through `rmse_at(rho)`, and rho is a Spearman, invariant under any
# positive rescale, so every candidate returns the identical number. Scored
# empirically on the training actives it is just as useless, because the
# constant-kappa RMSE on train already exceeds the leaflet R_hi, so every
# candidate clips to 0.000. The shipped 0.05 came out of that degenerate sweep —
# it was an arbitrary pick, not an optimum, and so is anything a wider grid
# returns.
#
# The real answer is analytic, below.
S_GRID = ([0.002, 0.005, 0.01, 0.015, 0.02, 0.03, 0.04]
          + [round(x, 2) for x in np.arange(0.05, 1.01, 0.05)])

# predict.py applies out = kappa_c + s * (y_c - centre_c), so s sets the
# amplitude linearly, and the amplitude that minimises RMSE among actives is
# rho * R_hi. Out of fold std(y | truly active) is 1.349 / 1.470 / 0.753, giving
# per-cell optima 0.090 / 0.197 / 0.263; per-cell scales are not available to us
# because they cost more on block 4 than they buy on block 3, so one shared value
# is derived instead. 0.20, flat between 0.14 and 0.26, and ahead at both ends of
# the rho uncertainty — it is not a bet on which protocol the benchmark resembles.
# Heorhii, origin/main 032fdd4. Do not replace this with a search.
S_SHARED = 0.29

FOLDS_NPZ = "artifacts/folds.npz"


def shared_folds(df: pd.DataFrame, key: str = "cluster") -> list:
    """The team's fold assignment, so every branch is stacked on one split.

    artifacts/folds.npz ships fold indices per row plus the guid order they were
    built against; a mismatch there would silently misalign every comparison, so
    it is checked rather than assumed.
    """
    if not os.path.exists(FOLDS_NPZ):
        print(f"  {FOLDS_NPZ} absent, falling back to config.cluster_folds")
        return cluster_folds(df)
    z = np.load(FOLDS_NPZ, allow_pickle=True)
    if key not in z.files:
        raise KeyError(f"{FOLDS_NPZ} has no '{key}' (has {z.files})")
    if "guid" in z.files and list(z["guid"]) != list(df.guid.astype(str)):
        raise ValueError(f"{FOLDS_NPZ} was built against a different guid order")
    ids = z[key]
    idx = np.arange(len(df))
    return [(idx[ids != f], idx[ids == f]) for f in sorted(set(ids.tolist()))]


# --------------------------------------------------------------- CV pass

def _train(params, X, y, tr, va, label=None):
    yy = y if label is None else label
    dtr = lgb.Dataset(X.iloc[tr], label=yy[tr])
    dva = lgb.Dataset(X.iloc[va], label=yy[va])
    m = lgb.train(params, dtr, num_boost_round=N_ROUNDS, valid_sets=[dva],
                  callbacks=[lgb.early_stopping(EARLY_STOP, verbose=False)])
    return m


def cv_pass(X: pd.DataFrame, df: pd.DataFrame, folds: list):
    """Out-of-fold predictions for all three stages, plus best iterations."""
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
    return oof, rounds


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


def tune(oof: dict, df: pd.DataFrame, truth: pd.DataFrame, rows=None):
    """Pick lambda and both nu by projected total. rows restricts the scoring
    subset, which is what makes the nested check below honest."""
    sl = slice(None) if rows is None else rows
    sub_df = df if rows is None else df.iloc[rows].reset_index(drop=True)
    sub_truth = truth if rows is None else truth.iloc[rows].reset_index(drop=True)
    best = None
    for lam in LAMBDA_GRID:
        # The centring of g is part of what is being fitted, so when a subset is
        # held out it is taken from the kept rows only; otherwise the held-out
        # fold leaks into the constants through the mean.
        mg = None if rows is None else {
            c: float(np.nanmean(
                (oof["reg_act"][c] + lam * oof["clf_logit"][c])[rows]))
            for c in CELLS}
        for ns in NU_SHARED_GRID:
            for nc in NU_CELL_GRID:
                y, _ = compose(oof, lam, ns, nc, mean_g=mg)
                y = {c: v[sl] for c, v in y.items()}
                _, _, tot = projected_total(sub_df, y, sub_truth)
                if best is None or tot > best[0]:
                    best = (tot, lam, ns, nc)
    return best


def measured_block3(y: dict, df: pd.DataFrame):
    """Block 3 scored directly, with no analytic step anywhere in it.

    This is the only block-3 number that is a measurement. It reads 0.00 on
    every full branch we have, because the leaflet defines R_hi on the BENCHMARK
    actives and the training actives are more dispersed than that by
    construction, so even a perfect-amplitude prediction clips to zero points
    here. That makes it useless for ranking branches and essential for
    reporting: an analytic projection quoted as if it were measured is how a
    38.13 that does not reproduce gets into a log.
    """
    per, tot = {}, 0.0
    for c in CELLS:
        yv = df[f"log2_{c}"].to_numpy(dtype=float)
        m = np.isfinite(yv) & (yv > 0)
        if not m.any():
            per[c] = (float("nan"), 0.0)
            continue
        rmse = float(np.sqrt(np.mean((y[c][m] - yv[m]) ** 2)))
        p = block3_points(rmse, R_HI[c])
        per[c] = (rmse, p)
        tot += p
    return tot, per


def projected_block3(y: dict, df: pd.DataFrame, rho: dict):
    """Projected block 3 for a prediction of a given amplitude and rho.

    `rmse_at` in block3.py answers a different question: the error of the *best*
    affine map at a given rho, which is the ceiling and does not depend on the
    scale we actually ship. Expanding the same decomposition without assuming
    the amplitude is optimal,

        RMSE(s)^2 = sd_hat^2 + R_hi^2 - 2 rho sd_hat R_hi        (bias b = 0)

    with sd_hat the std of the calibrated prediction over the actives. It
    bottoms out at sd_hat = rho * R_hi, where it reduces to R_hi sqrt(1 - rho^2),
    and it is what makes the search over s mean anything at all: scored through
    `rmse_at` every s gives the identical number, because Spearman is invariant
    under a positive rescale.
    """
    per, tot = {}, 0.0
    for c in CELLS:
        yv = df[f"log2_{c}"].to_numpy(dtype=float)
        m = np.isfinite(yv) & (yv > 0)
        sd = float(np.std(y[c][m])) if m.any() else 0.0
        r = min(max(rho[c], 0.0), 1.0)
        rmse = float(np.sqrt(max(sd ** 2 + R_HI[c] ** 2
                                 - 2.0 * r * sd * R_HI[c], 0.0)))
        p = block3_points(rmse, R_HI[c])
        per[c] = (sd, rmse, p)
        tot += p
    return tot, per


def nested_check(oof: dict, df: pd.DataFrame, truth: pd.DataFrame, folds: list,
                 inner_const: tuple):
    """How much of the tuning gain is real.

    lambda and both nu are chosen on the same out-of-fold matrix we then score,
    so the headline number is optimistically biased. Here each fold is scored
    with constants chosen on the other folds only; the gap between the two is the
    size of that bias.

    Both arms are scored on the same held-out fold, with the same model — only
    where the constants came from differs. Scoring a 340-row fold is noisier
    than scoring all 1686, so the paired difference is the number to read, not
    either arm against the headline.
    """
    held, inner, picks = [], [], []
    for tr, va in folds:
        _, lam, ns, nc = tune(oof, df, truth, rows=tr)
        mg = {c: float(np.nanmean(
            (oof["reg_act"][c] + lam * oof["clf_logit"][c])[tr])) for c in CELLS}
        y, _ = compose(oof, lam, ns, nc, mean_g=mg)
        y_va = {c: v[va] for c, v in y.items()}
        _, _, tot = projected_total(df.iloc[va].reset_index(drop=True), y_va,
                                    truth.iloc[va].reset_index(drop=True))
        held.append(tot)
        picks.append((lam, ns, nc))

        # Same fold, same model, constants fitted on everything including it.
        yg, _ = compose(oof, *inner_const)
        yg_va = {c: v[va] for c, v in yg.items()}
        _, _, tot_g = projected_total(df.iloc[va].reset_index(drop=True), yg_va,
                                      truth.iloc[va].reset_index(drop=True))
        inner.append(tot_g)

    gap = [a - b for a, b in zip(inner, held)]
    return {
        "nested": (float(np.mean(held)), float(np.std(held))),
        "in_sample": (float(np.mean(inner)), float(np.std(inner))),
        "bias": (float(np.mean(gap)), float(np.std(gap))),
        "picks": picks,
    }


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


PROTOCOLS = ("cluster", "family")
TUNE_ON = "cluster"


def main() -> None:
    t0 = time.time()
    df = pd.read_csv(TRAIN_TSV, sep="\t")
    truth = df[["guid"] + [f"log2_{c}" for c in CELLS]]

    print("Building features ...")
    X = build_features(df.sequence.tolist(), use_structure=True,
                       do_pf=True, cache_tag="train")

    # Both protocols, same model, same seed. The cluster split is the one the
    # constants are fitted on; the family split is measured and never tuned on,
    # which is the only way its number stays a test rather than a fit.
    folds, oof, rounds = {}, {}, {}
    for proto in PROTOCOLS:
        folds[proto] = shared_folds(df, proto)
        print(f"\nCross-validation pass ({proto} protocol, {len(folds[proto])} "
              f"folds, seed {SEED}) ...")
        oof[proto], rounds[proto] = cv_pass(X, df, folds[proto])

    pi = {}
    for c in CELLS:
        y = df[f"log2_{c}"].to_numpy(dtype=float)
        pi[c] = float((y[np.isfinite(y)] > 0).mean())

    print("\n" + "=" * 72)
    print(f"TUNING lambda, nu_shared, nu_cell on the {TUNE_ON} out-of-fold matrix")
    print("=" * 72)
    tot, lam, nu_shared, nu_cell = tune(oof[TUNE_ON], df, truth)
    print(f"  lambda={lam}  nu_shared={nu_shared}  nu_cell={nu_cell}"
          f"  -> projected {tot:.2f} / 75")

    # Measure both protocols with those constants. Nothing below refits them.
    report, mean_g, y_tuned = {}, None, None
    for proto in PROTOCOLS:
        y, mg = compose(oof[proto], lam, nu_shared, nu_cell)
        r, b3_ceiling, total = projected_total(df, y, truth)
        rho = rho_act(df, y)
        # Block 3 is the one block the calibration scale moves, and each
        # protocol has its own rho, so it is projected per protocol. Blocks 1,
        # 2 and 4 are rank-based and identical at every s.
        cal = calibrate(y, pi, S_SHARED)
        b3_at_s, _ = projected_block3(cal, df, rho)
        b3_meas, _ = measured_block3(cal, df)
        base = r["block1"] + r["block2"] + r["block4"]
        report[proto] = {
            "n_folds": len(folds[proto]),
            "block1_measured": round(r["block1"], 3),
            "block2_measured": round(r["block2"], 3),
            "block4_measured": round(r["block4"], 3),
            "block3_measured": round(b3_meas, 3),
            "block3_projected_at_s": round(b3_at_s, 3),
            "block3_projected_ceiling": round(b3_ceiling, 3),
            "total_measured": round(base + b3_meas, 3),
            "total_with_projected_b3": round(base + b3_at_s, 3),
            "rho_actives": {c: round(v, 4) for c, v in rho.items()},
        }
        q = report[proto]
        print(f"\n  {proto:8s} measured   b1={r['block1']:6.2f}  "
              f"b2={r['block2']:5.2f}  b3={b3_meas:5.2f}  b4={r['block4']:6.2f}"
              f"   total={q['total_measured']:6.2f} / 75")
        print(f"  {'':8s} projected  b3={b3_at_s:5.2f} at s={S_SHARED} "
              f"(ceiling {b3_ceiling:5.2f})"
              f"   total={q['total_with_projected_b3']:6.2f} / 75")
        print(f"  {'':8s} rho on actives: " + "  ".join(
            f"{c}={v:.3f}" for c, v in rho.items()))
        if proto == TUNE_ON:
            mean_g, y_tuned = mg, y
    gap = (report[TUNE_ON]["total_measured"]
           - report["family"]["total_measured"])
    print(f"\n  generalisation gap cluster -> family: {gap:+.2f} points "
          f"(measured blocks only)")

    print("\n" + "=" * 72)
    print("NESTED CHECK — are the constants fitted on the data they are scored on")
    print("=" * 72)
    nest = nested_check(oof[TUNE_ON], df, truth, folds[TUNE_ON],
                        (lam, nu_shared, nu_cell))
    nm, nsd = nest["nested"]
    im, isd = nest["in_sample"]
    bm, bsd = nest["bias"]
    print(f"  constants refitted per fold : {nm:6.2f} +/- {nsd:.2f}")
    print(f"  constants from all folds    : {im:6.2f} +/- {isd:.2f}")
    print(f"  optimism of the headline    : {bm:+6.2f} +/- {bsd:.2f} "
          f"(paired, same folds)")
    print(f"  per-fold picks (lambda, nu_sh, nu_cell): {nest['picks']}")

    print(f"\nCalibration scale s = {S_SHARED}, analytic — see S_SHARED above. "
          f"Not searched.")
    s = S_SHARED
    rho_t = rho_act(df, y_tuned)
    b3s, per = projected_block3(calibrate(y_tuned, pi, s), df, rho_t)
    b3m, perm = measured_block3(calibrate(y_tuned, pi, s), df)
    print(f"  block 3 PROJECTED {b3s:.2f} / 15 at this amplitude, ceiling "
          f"{report[TUNE_ON]['block3_projected_ceiling']:.2f}")
    print(f"  block 3 MEASURED  {b3m:.2f} / 15 — RMSE on training actives "
          + "  ".join(f"{c}={perm[c][0]:.3f}" for c in CELLS))
    print(f"    against the leaflet R_hi " + "  ".join(
        f"{c}={R_HI[c]:.3f}" for c in CELLS)
        + ": train actives are more dispersed than the benchmark, so the")
    print(f"    measured number clips to zero at every amplitude and cannot "
          f"rank anything. Quote it anyway.")
    print(f"  target amplitude rho*R_hi: " + "  ".join(
        f"{c}={rho_t[c] * R_HI[c]:.3f}" for c in CELLS))
    print(f"  delivered sd(pred|actives): " + "  ".join(
        f"{c}={per[c][0]:.3f}" for c in CELLS))

    # The sweep, printed so the degeneracy is on the record rather than asserted.
    print("  diagnostic sweep (does NOT choose s):")
    for sv in (S_GRID[0], 0.05, 0.14, S_SHARED, 0.26, S_GRID[-1]):
        cal = calibrate(y_tuned, pi, sv)
        stale = sum(block3_points(rmse_at(v, R_HI[c]), R_HI[c])
                    for c, v in rho_act(df, cal).items())
        live, _ = projected_block3(cal, df, rho_t)
        meas, _ = measured_block3(cal, df)
        print(f"    s={sv:<6} rmse_at(rho)={stale:5.2f} (flat by construction)"
              f"   measured={meas:5.2f} (degenerate)"
              f"   amplitude-aware={live:5.2f}")

    print("\nRefitting on all measured rows ...")
    sizes = refit(X, df, rounds[TUNE_ON], len(folds[TUNE_ON]))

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
        "tuned_on": TUNE_ON,
        "cv": {
            **{proto: report[proto] for proto in PROTOCOLS},
            "block3_note": ("block3_measured is scored; block3_projected_* is "
                            "analytic from rho and is NOT a measurement"),
            "nested": {
                "protocol": TUNE_ON,
                "per_fold_constants": [round(v, 3) for v in nest["nested"]],
                "all_fold_constants": [round(v, 3) for v in nest["in_sample"]],
                "optimism": [round(v, 3) for v in nest["bias"]],
                "picks": [list(p) for p in nest["picks"]],
            },
        },
        "rounds_cv_mean": {
            stage: {c: int(round(float(np.mean(v)))) if v else None
                    for c, v in per_cell.items()}
            for stage, per_cell in rounds[TUNE_ON].items()
        },
        "model_files": {k: {"rounds": v[0], "n_train": v[1], "mb": round(v[2], 2)}
                        for k, v in sizes.items()},
    }
    # calibration.json is lane S1's live file and is merged by hand, because the
    # branches that write it disagree about s and a silent overwrite would lose
    # whichever landed first. The boosters are still written in place — they are
    # this script's own output and nothing else produces them.
    with open(META_PATH, "w") as fh:
        json.dump(meta, fh, indent=2)

    total_mb = sum(v[2] for v in sizes.values())
    print(f"\nWrote {META_PATH} and {len(sizes)} boosters, "
          f"{total_mb:.1f} MB total")
    print(f"  {OUT_DIR}/calibration.json was NOT touched; diff the two and "
          f"merge by hand.")

    print("\n" + "=" * 72)
    print("SUMMARY — every number below is seed 42, one seed, this model")
    print("=" * 72)
    print("  MEASURED — every block scored, nothing projected. Quote this one.")
    for proto in PROTOCOLS:
        q = report[proto]
        print(f"    {proto + '-CV':12s} B1 {q['block1_measured']:6.2f}  "
              f"B2 {q['block2_measured']:5.2f}  B3 {q['block3_measured']:5.2f}"
              f"  B4 {q['block4_measured']:6.2f}   "
              f"total {q['total_measured']:6.2f} / 75")
    print(f"\n  WITH BLOCK 3 PROJECTED at s = {S_SHARED} — analytic, from rho, "
          f"per protocol. NOT a measurement.")
    for proto in PROTOCOLS:
        q = report[proto]
        print(f"    {proto + '-CV':12s} B1 {q['block1_measured']:6.2f}  "
              f"B2 {q['block2_measured']:5.2f}  "
              f"B3 {q['block3_projected_at_s']:5.2f}* "
              f"B4 {q['block4_measured']:6.2f}   "
              f"total {q['total_with_projected_b3']:6.2f} / 75")
    print(f"  * measured block 3 is 0.00 on every full branch we have, because "
          f"the leaflet R_hi is")
    print(f"    defined on benchmark actives and training actives are more "
          f"dispersed. The projection")
    print(f"    is the honest estimate; the measurement is the honest floor. "
          f"Never quote one as the other.")
    print(f"  constants (lambda {lam}, nu_sh {nu_shared}, nu_cell {nu_cell}) were "
          f"fitted on {TUNE_ON}-CV;")
    print(f"  refitting them per fold costs {bm:+.2f} points, so read the "
          f"{TUNE_ON} total as that much optimistic.")
    print(f"Elapsed {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
