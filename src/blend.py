"""Blend variant A with the variant G two-stage refinement, and test whether the
gain survives resampling.

Decomposition of the refinement, which follows from the separation theorem:

    y_hat_c = y_A_c + nu_shared * shared + nu_cell * (g_c - shared)

  shared = mean over cell types of the centred two-stage prediction
         -> identical for every cell, so pairwise deltas are untouched
         -> block 4 is preserved EXACTLY (verified: 16.42 at every nu_shared)
  g_c - shared = the cell-specific residual
         -> buys block 2, costs block 4

Both nu are tuned on the same out-of-fold predictions that we score, so the
measured gain is optimistically biased. The bootstrap below is a check on
whether it survives resampling, NOT a clean held-out estimate.

Run: .venv/bin/python src/blend.py
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, "src")
from block3 import block3_points, rmse_at  # noqa: E402
from scoring import CELLS, KAPPA, R_HI, score  # noqa: E402

NU_SHARED = 1.0
NU_CELL = 0.4
N_BOOT = 400
SEED = 0


def load():
    df = pd.read_csv("Data/WinOmicsHack_YP_IRES_train.tsv", sep="\t")
    a = np.load("artifacts/oof_variantA.npy")
    g = np.load("artifacts/oof_variantG.npy")
    y_a = {c: a[i] for i, c in enumerate(CELLS)}
    y_g = {c: g[i] - g[i].mean() for i, c in enumerate(CELLS)}
    shared = sum(y_g[c] for c in CELLS) / len(CELLS)
    return df, y_a, y_g, shared


def blended(y_a, y_g, shared, nu_shared=NU_SHARED, nu_cell=NU_CELL):
    return {c: y_a[c] + nu_shared * shared + nu_cell * (y_g[c] - shared)
            for c in CELLS}


def as_submission(df, yhat):
    out = df[["guid"]].copy()
    for c in CELLS:
        out[f"rel_{c}"] = np.power(2.0, np.clip(yhat[c], -30, 30))
    return out


def calibrate_shared(yhat: dict, df: pd.DataFrame, s: float) -> dict:
    """Common-scale calibration (section 7). Blocks 1, 2 and 4 are untouched."""
    out = {}
    for c in CELLS:
        y = df[f"log2_{c}"].to_numpy(dtype=float)
        pi = float((y[np.isfinite(y)] > 0).mean())
        thr = np.quantile(yhat[c], 1 - pi)
        m = yhat[c] >= thr
        out[c] = KAPPA[c] + s * (yhat[c] - float(yhat[c][m].mean()))
    return out


def rho_act(df, yhat):
    r = {}
    for c in CELLS:
        y = df[f"log2_{c}"].to_numpy(dtype=float)
        m = np.isfinite(y) & (y > 0)
        r[c] = float(spearmanr(yhat[c][m], y[m]).statistic)
    return r


def projected_total(df, yhat):
    r = score(as_submission(df, yhat), df[["guid"] + [f"log2_{c}" for c in CELLS]])
    b3 = sum(block3_points(rmse_at(v, R_HI[c]), R_HI[c])
             for c, v in rho_act(df, yhat).items())
    return r, b3, r["block1"] + r["block2"] + r["block4"] + b3


def main():
    df, y_a, y_g, shared = load()
    y_b = blended(y_a, y_g, shared)

    print("=" * 72)
    print("VARIANT A vs BLEND (A + two-stage refinement)")
    print("=" * 72)
    rows = []
    for name, yh in (("A alone", y_a), ("A + G blend", y_b)):
        r, b3, tot = projected_total(df, yh)
        rows.append({"model": name, "block1": round(r["block1"], 2),
                     "block2": round(r["block2"], 2), "block4": round(r["block4"], 2),
                     "block3_proj": round(b3, 2), "total_proj": round(tot, 2)})
    print(pd.DataFrame(rows).to_string(index=False))

    print()
    print("=" * 72)
    print(f"CLUSTER BOOTSTRAP, {N_BOOT} resamples — is the gain real?")
    print("=" * 72)
    rng = np.random.default_rng(SEED)
    clusters = df.cluster.to_numpy()
    uniq = np.unique(clusters)
    idx_of = {c: np.where(clusters == c)[0] for c in uniq}
    truth_cols = ["guid"] + [f"log2_{c}" for c in CELLS]

    diffs = []
    for _ in range(N_BOOT):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([idx_of[c] for c in pick])
        sub = df.iloc[idx].reset_index(drop=True)
        sub = sub.assign(guid=[f"g{i}" for i in range(len(sub))])
        t = sub[truth_cols]
        ta = {c: y_a[c][idx] for c in CELLS}
        tb = {c: y_b[c][idx] for c in CELLS}
        try:
            ra = score(as_submission(sub, ta), t)
            rb = score(as_submission(sub, tb), t)
        except ValueError:
            continue
        # blocks 1, 2, 4 only: block 3 is not measurable on a train proxy
        da = ra["block1"] + ra["block2"] + ra["block4"]
        db = rb["block1"] + rb["block2"] + rb["block4"]
        diffs.append(db - da)

    d = np.asarray(diffs)
    lo, hi = np.percentile(d, [2.5, 97.5])
    print(f"n resamples kept      {len(d)}")
    print(f"mean gain (b1+b2+b4)  {d.mean():+.3f}")
    print(f"95 % interval         [{lo:+.3f}, {hi:+.3f}]")
    print(f"share of resamples > 0  {float((d > 0).mean()):.1%}")
    if lo > 0:
        print("-> gain is consistent across resamples")
    else:
        print("-> interval covers zero: the gain is NOT established")

    print()
    print("=" * 72)
    print("FINAL: blend + common-scale calibration")
    print("=" * 72)
    best = (None, -1.0)
    for s in np.arange(0.05, 1.01, 0.05):
        cal = calibrate_shared(y_b, df, float(s))
        b3 = sum(block3_points(rmse_at(v, R_HI[c]), R_HI[c])
                 for c, v in rho_act(df, cal).items())
        if b3 > best[1]:
            best = (float(s), b3)
    r, _, _ = projected_total(df, y_b)
    print(f"best common scale s = {best[0]:.2f}  ->  block 3 projected {best[1]:.2f} / 15")
    print(f"measured blocks 1, 2, 4: {r['block1']:.2f} + {r['block2']:.2f} + "
          f"{r['block4']:.2f} = {r['block1']+r['block2']+r['block4']:.2f} / 60")
    print(f"PROJECTED TOTAL: {r['block1']+r['block2']+r['block4']+best[1]:.2f} / 75")

    cal = calibrate_shared(y_b, df, best[0])
    np.save("artifacts/oof_best.npy", np.vstack([cal[c] for c in CELLS]))
    print("\nSaved artifacts/oof_best.npy (calibrated, submission-ready scale)")


if __name__ == "__main__":
    main()
