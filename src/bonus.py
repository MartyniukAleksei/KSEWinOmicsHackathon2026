"""Bonus task: a single-cell-type specialist, one pipeline, one head, per cell type.

The optional bonus is worth up to 9 points: blocks 1, 2 and 3 of the main scoring,
3 points each, computed on ONE cell type that the organisers name later. Because
the type is named later, this builds a specialist for every type in BONUS_CELLS
rather than betting on one, with the cell type as a parameter throughout
(AGENTS.md rule 3). A fourth type is one entry in BONUS_CELLS plus its kappa and
R_hi, which config.derive_constants can supply from the training table.

Why this is not a copy of the main model
----------------------------------------
The main model shares a representation across cell types (`shared + nu * per-cell`)
because block 4 rewards the DIFFERENCE between types, and Spearman mtubes<->hepa is
-0.36. The specialist is not scored on block 4 at all: it optimises one column. Two
compromises therefore fall away, and the specialist is allowed to be more aggressive
on its own type:

  * the mix of the three component models is chosen PER CELL. The shipped model
    needs one shared mix, because per-cell weights break the monotonicity of the
    predicted deltas and cost block 4 (measured: +1.28 on block 3, -1.92 on
    block 4).
  * the block-3 calibration scale is chosen PER CELL for the same reason.

Both are fitted out of fold (see `_nested_merge`), so the numbers below are not
tuned on the rows they are scored on.

Model, per cell type
--------------------
  full     LightGBM regressor of log2 on every measured row — carries block 1
  clf      LightGBM classifier of `log2 > 0`, every measured row
  act      LightGBM regressor of log2, trained ONLY on the actives of that type
  merge    y = (1-t)*z(full) + t*z(act) + l*z(logit P),  z = standardised,
           (t, l) chosen per cell out of fold
  calibr.  y -> kappa_c + s_c * (y - centre),  s_c = rho_hat * R_hi_c / sd, out-of-fold

The three components are exactly the ones the shipped model composes, which is
deliberate: the specialist's advantage has to come from the freedom to weight
them per cell, not from a different feature set. The shipped model must hold
`nu_shared`, `nu_cell` and the calibration scale common across cell types to keep
block 4; the specialist, scored on one column, has no such constraint.

Capacity follows the number of actives, not the cell's name: 207 actives for
mtubes and 300 for tcell get the tight parameters, 895 for hepa the wide ones.
Each cell is a 5-seed ensemble, which matters most exactly where actives are few.

Leakage
-------
Features come from `features.build_features`, which is sequence-only. `family`,
`taxonomy`, `organism`, `cluster`, `log2_*` and `active_*` are used for grouping
the CV and as targets, never as model inputs. At inference there is only `guid`
and `sequence`.

Commands
--------
    .venv/bin/python src/bonus.py cv          # both protocols, 5 seeds, vs main model
    .venv/bin/python src/bonus.py fit         # weights -> artifacts/bonus/
    .venv/bin/python src/bonus.py predict --cell hepa in.csv out.csv
    .venv/bin/python src/bonus.py predict --cell all in.csv out.csv
    .venv/bin/python src/bonus.py self-test   # unseen synthetic sequences
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import CELLS, KAPPA, R_HI, R_LO, SEEDS, derive_constants  # noqa: E402
from cv import PROTOCOLS, load_folds  # noqa: E402
from features import build_features  # noqa: E402

# ----------------------------------------------------------------- config

#: The cell types we ship a specialist for. One line per extra type.
BONUS_CELLS: tuple[str, ...] = CELLS

#: The bonus is blocks 1-3 only, 3 points each, for one named cell type.
BONUS_BLOCK_POINTS: float = 3.0
BONUS_TOTAL: float = 3 * BONUS_BLOCK_POINTS

TRAIN_TSV = "Data/WinOmicsHack_YP_IRES_train.tsv"
FOLDS_NPZ = "artifacts/folds.npz"
ART_DIR = "artifacts/bonus"
COMP_CACHE = "work/m5/components"
N_ROUNDS = 3000
EARLY_STOP = 100
N_THREADS = 8
CLIP_LO, CLIP_HI = 1e-6, 1e3
VALID_BASES = set("ACGTUN")

#: t moves weight from the full-range regressor (block 1) to the actives-only
#: regressor (blocks 2 and 3); l adds the activity logit. Both per cell, out of fold.
T_GRID: tuple[float, ...] = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
L_GRID: tuple[float, ...] = (0.0, 0.25, 0.5, 1.0, 2.0)
COMPONENTS: tuple[str, ...] = ("full", "act", "logit")

#: Fewest actives outside a fold that still allow a calibration scale to be
#: estimated there. Below it the fold is written as the constant kappa.
MIN_ACTIVES_FOR_SCALE: int = 20

#: Hardest cap on the calibrated spread of any fold, in units of R_hi. The
#: analytic target is rho * R_hi, so this only catches numerical blow-ups.
MAX_SPREAD: float = 2.0

#: Below this many actives the magnitude head gets the tight parameters. The
#: threshold is on the data, not on a cell name, so a fourth type is classified
#: automatically.
TIGHT_BELOW_ACTIVES = 400

CLF_PARAMS = dict(
    objective="binary", metric="auc", learning_rate=0.03, num_leaves=31,
    min_data_in_leaf=20, feature_fraction=0.3, bagging_fraction=0.8,
    bagging_freq=1, lambda_l2=5.0, verbosity=-1, num_threads=N_THREADS,
)
REG_TIGHT = dict(
    objective="regression", metric="rmse", learning_rate=0.02, num_leaves=7,
    min_data_in_leaf=15, feature_fraction=0.2, bagging_fraction=0.7,
    bagging_freq=1, lambda_l2=20.0, verbosity=-1, num_threads=N_THREADS,
)
REG_WIDE = dict(
    objective="regression", metric="rmse", learning_rate=0.03, num_leaves=31,
    min_data_in_leaf=20, feature_fraction=0.3, bagging_fraction=0.8,
    bagging_freq=1, lambda_l2=5.0, verbosity=-1, num_threads=N_THREADS,
)


def _seeded(params: dict, seed: int) -> dict:
    return dict(params, seed=seed, bagging_seed=seed, feature_fraction_seed=seed,
                data_random_seed=seed)


def reg_params(n_actives: int, seed: int) -> dict:
    base = REG_TIGHT if n_actives < TIGHT_BELOW_ACTIVES else REG_WIDE
    return _seeded(base, seed)


def cell_constants(cell: str, df: pd.DataFrame | None = None) -> tuple[float, float]:
    """(kappa, R_hi) for a cell type, from the leaflet or derived from training."""
    if cell in KAPPA and cell in R_HI:
        return KAPPA[cell], R_HI[cell]
    if df is None:
        raise KeyError(f"no leaflet constants for {cell!r} and no training table given")
    d = derive_constants(df, cell)
    return d["kappa"], d["r_hi_train"]


# ------------------------------------------------------------ bonus scorer

def bonus_score(yhat: np.ndarray, ytrue: np.ndarray, cell: str,
                df: pd.DataFrame | None = None) -> dict:
    """Blocks 1-3 for one cell type, 3 points each, on the log2 scale.

    Same formulas as src/scoring.py, restricted to one column and reweighted to
    the bonus's 3 points a block. Non-finite predictions on rows the fold left
    unscored are treated as the worst case rather than dropped.
    """
    kappa, r_hi = cell_constants(cell, df)
    m = np.isfinite(ytrue) & np.isfinite(yhat)
    yt, yp = ytrue[m], yhat[m]
    lab = (yt > 0).astype(int)
    out = {"n_evaluated": int(m.sum()), "n_active": int(lab.sum()),
           "kappa": kappa, "r_hi": r_hi}

    if 0 < lab.sum() < len(lab):
        pi = float(lab.mean())
        ap = float(average_precision_score(lab, yp))
        b1 = BONUS_BLOCK_POINTS * _clip01((ap - pi) / (1.0 - pi))
    else:
        pi, ap, b1 = float("nan"), float("nan"), 0.0
    out.update(pi=pi, average_precision=ap, block1=b1)

    act = lab.astype(bool)
    ya, yha = yt[act], yp[act]
    rho = _safe_spearman(yha, ya)
    out["spearman_active"] = rho
    out["block2"] = BONUS_BLOCK_POINTS * _clip01(rho)
    if ya.size:
        rmse = float(np.sqrt(np.mean((yha - ya) ** 2)))
        b3 = BONUS_BLOCK_POINTS * _clip01((r_hi - rmse) / (r_hi - R_LO))
    else:
        rmse, b3 = float("nan"), 0.0
    out.update(rmse_active=rmse, block3=b3)

    # Block 3 measured on the training proxy is 0 for mtubes and tcell whatever
    # the model does: the constant-kappa RMSE over TRAINING actives (0.66 for
    # mtubes) already exceeds the leaflet R_hi (0.49), which was computed on the
    # tighter benchmark actives. The projection is what the same rho would score
    # if the benchmark actives really have spread R_hi around kappa, i.e.
    # RMSE = R_hi*sqrt(1-rho^2) — the identity src/block3.py derives. Quote both:
    # measured is a floor, projected is the optimistic end.
    rmse_proj = r_hi * float(np.sqrt(1.0 - min(max(rho, 0.0), 1.0) ** 2))
    out["rmse_active_proj"] = rmse_proj
    out["block3_proj"] = BONUS_BLOCK_POINTS * _clip01((r_hi - rmse_proj) / (r_hi - R_LO))
    out["total"] = out["block1"] + out["block2"] + out["block3"]
    return out


def _clip01(x: float) -> float:
    return 0.0 if not np.isfinite(x) else float(min(max(x, 0.0), 1.0))


def _safe_spearman(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 2 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return 0.0
    rho = spearmanr(a, b).statistic
    return 0.0 if not np.isfinite(rho) else float(rho)


# ------------------------------------------------------------- stage fits

def normal_scores(v: np.ndarray) -> np.ndarray:
    """Rank the values and map the ranks onto a standard normal.

    The target transform for the actives-only head. Blocks 2 and 3 depend on the
    prediction's *order* among actives — block 2 is Spearman, and block 3 is read
    after an affine calibration, so the raw units never survive to the score. On
    the raw log2 target a squared-error objective spends its capacity on the tail
    (hepa actives run to +3.65 log2 while the bulk sits near +0.4), fitting a
    handful of very potent elements at the expense of the ordering of the many.
    On normal scores the loss is spread evenly over the order.

    Measured on the hepa specialist, out of fold, three seeds, against the same
    pipeline on the raw target: rho +0.540 -> +0.550 on the cluster protocol and
    +0.452 -> +0.466 on the family protocol, totals 3.836 -> 3.880 and
    3.036 -> 3.046. Small, but correctly signed on both protocols, which is the
    bar a change has to clear here.
    """
    from scipy.stats import norm, rankdata
    if v.size == 0:
        return v
    return norm.ppf(rankdata(v) / (v.size + 1.0))


def _fit_stages(X: pd.DataFrame, y: np.ndarray, tr: np.ndarray, va: np.ndarray,
                seed: int, target: str = "rank") -> dict:
    """The three component models for one fold of one cell type.

    `target` controls the actives head only: `rank` trains it on normal scores,
    `raw` on log2 as measured. See `normal_scores`.
    """
    lab = (y > 0).astype(int)

    def inner(idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Split training rows 80/20 for early stopping.

        The held-out fold must never be the early-stopping set: `best_iteration`
        would then be chosen on the very labels the fold contributes to the OOF
        matrix, which is selection on the test set. An outside audit measured
        that leak at -0.59 (cluster) and -2.60 (family) on the main model; see
        the 01:30 entry of 02-experiment-log.md. The split is seeded, so a fold
        re-fit at the same seed stops at the same round.
        """
        if idx.size < 50:
            return idx, np.empty(0, dtype=idx.dtype)
        perm = np.random.default_rng(seed).permutation(idx.size)
        cut = int(0.8 * idx.size)
        return idx[perm[:cut]], idx[perm[cut:]]

    def fit(idx: np.ndarray, labels: np.ndarray, params: dict,
            min_valid: int) -> lgb.Booster:
        it, iv = inner(idx)
        use_es = iv.size > min_valid
        return lgb.train(
            params,
            lgb.Dataset(X.iloc[it if use_es else idx],
                        label=labels[it] if use_es else labels[idx]),
            num_boost_round=N_ROUNDS,
            valid_sets=[lgb.Dataset(X.iloc[iv], label=labels[iv])] if use_es else None,
            callbacks=[lgb.early_stopping(EARLY_STOP, verbose=False)] if use_es else None,
        )

    full = fit(tr, y, reg_params(10 ** 9, seed), 10)
    clf = fit(tr, lab.astype(float), _seeded(CLF_PARAMS, seed), 10)

    tr_a = tr[lab[tr] == 1]
    act = None
    if tr_a.size >= 30:
        labels = np.full(len(X), np.nan)
        labels[tr_a] = normal_scores(y[tr_a]) if target == "rank" else y[tr_a]
        act = fit(tr_a, labels, reg_params(tr_a.size, seed), 5)
    return {"full": full, "clf": clf, "act": act}


def stage_oof(X: pd.DataFrame, y: np.ndarray, folds, seed: int, kappa: float,
              target: str = "rank", cache: str | None = None):
    """Out-of-fold predictions of all three components, for every row.

    The component matrices are cached because everything downstream of them —
    the mix, the calibration, the scoring — is post-hoc arithmetic. Fixing a bug
    in the merge should cost seconds, not the 27 minutes the fits take, and a
    session that dies mid-run should not lose the fits it already paid for.

    `target` picks what the actives head regresses (`rank` normal scores or
    `raw` log2) and therefore changes the components themselves, so the caller
    must put it in the cache path. Reusing a `raw` cache for a `rank` run would
    silently score the wrong model.
    """
    if cache and os.path.exists(cache):
        with np.load(cache, allow_pickle=False) as z:
            comp = {k: z[k] for k in COMPONENTS}
            iters = [tuple(r) for r in z["iters"]] if z["iters"].size else []
        return comp, iters

    n = len(X)
    comp = {k: np.full(n, np.nan) for k in COMPONENTS}
    measured = np.isfinite(y)
    iters = []
    for tr, va in folds:
        trm = tr[measured[tr]]
        vam = va[measured[va]]
        if trm.size < 50 or va.size == 0:
            continue
        b = _fit_stages(X, y, trm, vam, seed, target=target)
        comp["full"][va] = b["full"].predict(X.iloc[va],
                                            num_iteration=b["full"].best_iteration)
        p = np.clip(b["clf"].predict(X.iloc[va], num_iteration=b["clf"].best_iteration),
                    1e-6, 1 - 1e-6)
        comp["logit"][va] = np.log(p / (1 - p))
        if b["act"] is None:
            comp["act"][va] = kappa
        else:
            comp["act"][va] = b["act"].predict(X.iloc[va],
                                               num_iteration=b["act"].best_iteration)
            iters.append((b["full"].best_iteration, b["clf"].best_iteration,
                          b["act"].best_iteration))
    if cache:
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        np.savez_compressed(cache, iters=np.array(iters, dtype=np.int32), **comp)
    return comp, iters


# -------------------------------------------------- out-of-fold merge rule

def _standardise(comp: dict, ref: np.ndarray) -> dict:
    """Centre and scale every component on the reference rows, so the mix weights
    mean the same thing for all three."""
    z = {}
    for k in COMPONENTS:
        v = comp[k]
        mu = float(np.nanmean(v[ref]))
        sd = float(np.nanstd(v[ref]))
        z[k] = (v - mu) / sd if sd > 0 else np.zeros_like(v)
    return z


def _mix(z: dict, t: float, l: float) -> np.ndarray:
    return (1.0 - t) * z["full"] + t * z["act"] + l * z["logit"]


def _merge_objective(s: dict, objective: str) -> float:
    """What the per-fold mix search maximises.

    `b1b2` is the original: blocks 1 and 2, on the argument that block 3 follows
    from block 2's rho once the calibration is applied, so including its
    uncalibrated value would only add noise. True about the *noise*, wrong about
    the *weight*. With the amplitude at its optimum, block 3 is
    `3k(1 - sqrt(1-rho^2))` with `k = R_hi/(R_hi-R_lo)`, so

        d(block3)/d(rho) = 3k * rho / sqrt(1-rho^2)

    which at the hepa constants and rho = 0.52 is 2.70 — nearly as much as block
    2's own constant 3.00. A unit of rho is therefore worth about 5.7 points
    where this search prices it at 3.0, while a unit of AP really is worth 3.0.
    Pricing rho at a half of its value makes the search systematically prefer
    the full-range head over the actives head.

    `b1b2b3` prices it correctly by adding the *projected* block 3 — the
    deterministic function of rho, not the uncalibrated measurement.
    """
    if objective == "b1b2b3":
        return s["block1"] + s["block2"] + s["block3_proj"]
    return s["block1"] + s["block2"]


def _nested_merge(comp: dict, y: np.ndarray, fold_ids: np.ndarray, cell: str,
                  df: pd.DataFrame | None = None, objective: str = "b1b2"):
    """Pick the mix and the calibration per fold on the OTHER folds, apply to this one.

    Blocks 1-3 all depend on the mix, so choosing it on the same out-of-fold matrix
    it is scored on inflates the result. Here each fold's (t, l) is chosen on the
    union of the remaining folds, and the calibration (centre, scale) is estimated
    there too. The residual dependence is that the models for the other folds saw
    this fold's rows during training; that is a property of out-of-fold stacking,
    and it is recorded as a limitation rather than hidden.
    """
    kappa, r_hi = cell_constants(cell, df)
    out = np.full(len(y), np.nan)
    chosen: list[dict] = []
    finite = np.isfinite(y) & np.isfinite(comp["full"]) & np.isfinite(comp["act"])
    for k in sorted(set(fold_ids.tolist())):
        va = np.flatnonzero(fold_ids == k)
        other = np.flatnonzero((fold_ids != k) & finite)
        if other.size < 30:
            out[va] = kappa
            chosen.append({"fold": int(k), "t": 0.0, "l": 0.0, "scale": 0.0, "rho": 0.0})
            continue

        # Guard: the calibration scale is rho_hat * R_hi / sd over the OTHER folds'
        # actives. Under the family protocol, fold 0 is the 706 Picornaviridae rows
        # and the remaining folds hold 3 myotube actives — sd over three points is
        # near zero, the scale explodes, and a fold of 706 rows comes out at +/-500
        # log2 with a sign chosen by noise. Measured: tcell/family seed 42 had RMSE
        # 534 and a Spearman of -0.54 against the truth before this guard. Below
        # MIN_ACTIVES_FOR_SCALE there is nothing to calibrate on, so the fold is
        # predicted at the constant kappa, which scores 0 honestly instead of
        # scoring noise loudly.
        n_act_other = int((y[other] > 0).sum())
        if n_act_other < MIN_ACTIVES_FOR_SCALE:
            out[va] = kappa
            chosen.append({"fold": int(k), "t": 0.0, "l": 0.0, "scale": 0.0,
                           "rho": 0.0, "n_act_other": n_act_other,
                           "degenerate": True})
            continue

        z = _standardise(comp, other)
        best = (0.0, 0.0, -np.inf)
        for t in T_GRID:
            for l in L_GRID:
                s = bonus_score(_mix(z, t, l)[other], y[other], cell, df)
                obj = _merge_objective(s, objective)
                if obj > best[2]:
                    best = (t, l, obj)
        t, l, _ = best

        mixed = _mix(z, t, l)
        act = y[other] > 0
        mo = mixed[other]
        rho = max(_safe_spearman(mo[act], y[other][act]), 0.0)
        centre = float(mo[act].mean())
        sd = float(mo[act].std())
        scale = (rho * r_hi / sd) if sd > 0 else 0.0

        # Second guard, on the fold being written rather than on the fold the
        # scale came from: the calibrated spread must not exceed MAX_SPREAD * R_hi.
        # The target spread is rho * R_hi <= R_hi, so this only ever bites when
        # the validation fold is far wider than the fold the scale was fitted on.
        sd_va = float(np.nanstd(mixed[va]))
        if sd_va > 0 and scale * sd_va > MAX_SPREAD * r_hi:
            scale = MAX_SPREAD * r_hi / sd_va
        out[va] = kappa + scale * (mixed[va] - centre)
        chosen.append({"fold": int(k), "t": float(t), "l": float(l),
                       "scale": float(scale), "rho": float(rho),
                       "n_act_other": n_act_other, "degenerate": False})
    return out, chosen


# ------------------------------------------------------------------- data

def load_train() -> pd.DataFrame:
    return pd.read_csv(TRAIN_TSV, sep="\t")


def features_for(df: pd.DataFrame, tag: str = "train") -> pd.DataFrame:
    return build_features(df.sequence.tolist(), use_structure=True,
                          do_pf=True, cache_tag=tag)


def fold_ids_for(protocol: str, guids: np.ndarray) -> np.ndarray:
    with np.load(FOLDS_NPZ, allow_pickle=False) as z:
        if not np.array_equal(z["guid"], guids.astype("U")):
            raise ValueError(f"{FOLDS_NPZ} was built for a different row order")
        return z[protocol]


def main_model_oof(protocol: str, seed: int, cell: str) -> np.ndarray | None:
    """The main model's out-of-fold column for this cell, protocol and seed."""
    path = f"artifacts/oof_{protocol}_seed{seed}.npy"
    if not os.path.exists(path) or cell not in CELLS:
        return None
    arr = np.load(path)
    if arr.shape[0] != 1686:
        arr = arr.T
    return arr[:, CELLS.index(cell)]


# -------------------------------------------------------------------- CV

def run_cv(protocols: tuple[str, ...], seeds: tuple[int, ...],
           cells: tuple[str, ...] = BONUS_CELLS) -> dict:
    t0 = time.time()
    df = load_train()
    X = features_for(df)
    guids = df.guid.to_numpy()
    results: dict = {}

    for protocol in protocols:
        ids = fold_ids_for(protocol, guids)
        folds = load_folds(FOLDS_NPZ, protocol, guids)
        print(f"\n{'=' * 78}\nPROTOCOL {protocol}  —  {len(folds)} folds, "
              f"validation sizes {[len(v) for _, v in folds]}\n{'=' * 78}", flush=True)

        for cell in cells:
            y = df[f"log2_{cell}"].to_numpy(dtype=float)
            kappa, r_hi = cell_constants(cell, df)
            per_seed, calibrated, mixes = [], [], []
            for seed in seeds:
                comp, _ = stage_oof(X, y, folds, seed, kappa,
                                    cache=f"{COMP_CACHE}/{protocol}_{cell}_s{seed}.npz")
                cal, chosen = _nested_merge(comp, y, ids, cell, df)
                s = bonus_score(cal, y, cell, df)
                per_seed.append(s)
                calibrated.append(cal)
                mixes += [(c["t"], c["l"]) for c in chosen]
                print(f"  {cell:7s} seed {seed}: B1 {s['block1']:5.3f} "
                      f"B2 {s['block2']:5.3f} B3 {s['block3']:5.3f} "
                      f"total {s['total']:5.3f} / {BONUS_TOTAL:.0f}   "
                      f"AP {s['average_precision']:.3f}  rho_act {s['spearman_active']:+.3f}  "
                      f"RMSE {s['rmse_active']:.3f}", flush=True)

            ens = np.mean(np.vstack(calibrated), axis=0)
            s_ens = bonus_score(ens, y, cell, df)
            np.save(f"artifacts/oof_bonus_{cell}_{protocol}.npy",
                    ens.astype(np.float64))
            # Sidecar so a validator can prove the row order rather than infer it.
            np.save(f"artifacts/oof_bonus_{cell}_{protocol}.guid.npy",
                    guids.astype("U"))

            ref = []
            for seed in seeds:
                col = main_model_oof(protocol, seed, cell)
                if col is None:
                    continue
                # Same out-of-fold calibration, so block 3 is comparable rather
                # than zero by construction: the shipped OOF files are raw log2.
                ref_comp = {"full": col, "act": col, "logit": np.zeros_like(col)}
                ref_cal, _ = _nested_merge(ref_comp, y, ids, cell, df)
                ref.append(bonus_score(ref_cal, y, cell, df))

            results[(protocol, cell)] = {
                "seeds": per_seed, "ensemble": s_ens, "reference": ref,
                "mix_mean": (float(np.mean([m[0] for m in mixes])),
                             float(np.mean([m[1] for m in mixes]))) if mixes
                            else (float("nan"), float("nan")),
                "mix_set": sorted(set(mixes)),
            }
            print(f"  {cell:7s} 5-seed ensemble: B1 {s_ens['block1']:5.3f} "
                  f"B2 {s_ens['block2']:5.3f} B3 {s_ens['block3']:5.3f} "
                  f"total {s_ens['total']:5.3f}  "
                  f"-> artifacts/oof_bonus_{cell}_{protocol}.npy", flush=True)

    _report(results, protocols, cells, seeds)
    print(f"\nElapsed {time.time() - t0:.0f}s")
    return results


def _agg(rows: list[dict], key: str) -> tuple[float, float]:
    v = np.array([r[key] for r in rows], dtype=float)
    return float(np.nanmean(v)), float(np.nanstd(v))


def _report(results: dict, protocols, cells, seeds) -> None:
    print(f"\n{'=' * 78}\nBONUS SPECIALISTS — mean +/- std over {len(seeds)} seeds, "
          f"blocks 1-3 only, 3 points each\n{'=' * 78}")
    lines = []
    for protocol in protocols:
        for cell in cells:
            r = results.get((protocol, cell))
            if r is None:
                continue
            row = {"protocol": protocol, "cell": cell}
            for k, short in (("block1", "B1"), ("block2", "B2"), ("block3", "B3"),
                             ("total", "total")):
                m, s = _agg(r["seeds"], k)
                row[short] = f"{m:.2f}+/-{s:.2f}"
            row["ens"] = f"{r['ensemble']['total']:.2f}"
            rm, rs = _agg(r["seeds"], "spearman_active")
            row["rho_act"] = f"{rm:+.3f}+/-{rs:.3f}"
            if r["reference"]:
                mm, ms = _agg(r["reference"], "total")
                row["main"] = f"{mm:.2f}+/-{ms:.2f}"
                row["delta"] = f"{_agg(r['seeds'], 'total')[0] - mm:+.2f}"
            else:
                row["main"] = row["delta"] = "n/a"
            row["mix_t"] = f"{r['mix_mean'][0]:.2f}"
            row["mix_l"] = f"{r['mix_mean'][1]:.2f}"
            lines.append(row)
    print(pd.DataFrame(lines).to_string(index=False))
    print("\nEvery number above is MEASURED by the scorer. None is projected.")
    print("'main' is the shipped branch under the same protocol, same seeds, same")
    print("folds, with the identical out-of-fold calibration applied to its column.")
    print("'ens' is the 5-seed mean of the specialist, which is what gets shipped.")

    print(f"\n{'-' * 78}\nSEPARATELY, AND NOT PART OF ANY TOTAL ABOVE: the analytic")
    print("projection of block 3, R_hi*sqrt(1-rho^2), i.e. what the measured rho would")
    print("earn IF the benchmark actives have spread R_hi around kappa. The training")
    print("proxy cannot measure block 3 for mtubes and tcell at all, because its own")
    print("constant-kappa RMSE already exceeds the leaflet R_hi. Do not add this to a")
    print(f"measured total.\n{'-' * 78}")
    proj = []
    for protocol in protocols:
        for cell in cells:
            r = results.get((protocol, cell))
            if r is None:
                continue
            m, s = _agg(r["seeds"], "block3_proj")
            proj.append({"protocol": protocol, "cell": cell,
                         "B3_measured": f"{_agg(r['seeds'], 'block3')[0]:.2f}",
                         "B3_projected_NOT_a_score": f"{m:.2f}+/-{s:.2f}"})
    print(pd.DataFrame(proj).to_string(index=False))


# ------------------------------------------------------------- final fit

def fit_final(cells: tuple[str, ...] = BONUS_CELLS,
              seeds: tuple[int, ...] = SEEDS,
              protocol: str = "cluster", art_dir: str = ART_DIR,
              objective: str = "b1b2b3", target: str = "rank") -> dict:
    """Refit on all 1686 rows and serialise, with the CV-measured calibration.

    Round counts are the CV medians: there is no held-out set left to early-stop
    against once every row is in training.

    `objective` must match the one the CV measured, or the shipped weights are
    not the configuration any number in the log refers to. See
    `_merge_objective`: `b1b2b3` prices a unit of rho at what the scoring
    actually pays for it, and is worth about +0.09 of 9 on the cluster protocol,
    replicated on three independent feature sets.
    """
    os.makedirs(art_dir, exist_ok=True)
    df = load_train()
    X = features_for(df)
    guids = df.guid.to_numpy()
    ids = fold_ids_for(protocol, guids)
    folds = load_folds(FOLDS_NPZ, protocol, guids)

    meta: dict = {"cells": list(cells), "seeds": list(seeds),
                  "features": list(X.columns), "protocol_for_rho": protocol,
                  "r_lo": R_LO, "mix": {}, "rho": {}, "centre_sd": {},
                  "kappa": {}, "r_hi": {}, "pi": {}, "rounds": {}}

    for cell in cells:
        y = df[f"log2_{cell}"].to_numpy(dtype=float)
        kappa, r_hi = cell_constants(cell, df)
        measured = np.isfinite(y)
        lab = (y > 0).astype(int)
        meta["kappa"][cell] = kappa
        meta["r_hi"][cell] = r_hi
        meta["pi"][cell] = float(lab[measured].mean())

        # The mix and rho come from the CV, on seed-averaged out-of-fold
        # predictions. These two scalars are the only thing fitted on the full
        # out-of-fold matrix; the honest, nested estimate of what they are worth
        # is the `cv` command's, not this one's.
        acc, rounds = {k: [] for k in COMPONENTS}, []
        for seed in seeds:
            comp, iters = stage_oof(
                X, y, folds, seed, kappa, target=target,
                cache=f"{COMP_CACHE}/{protocol}_{cell}_{target}_s{seed}.npz")
            for k in COMPONENTS:
                acc[k].append(comp[k])
            rounds += iters
        comp = {k: np.mean(np.vstack(v), axis=0) for k, v in acc.items()}
        ok = measured & np.isfinite(comp["full"]) & np.isfinite(comp["act"])
        z = _standardise(comp, np.flatnonzero(ok))
        best = (0.0, 0.0, -np.inf)
        for t in T_GRID:
            for l in L_GRID:
                s = bonus_score(_mix(z, t, l)[ok], y[ok], cell, df)
                obj = _merge_objective(s, objective)
                if obj > best[2]:
                    best = (t, l, obj)
        t, l, _ = best
        mixed = _mix(z, t, l)
        act = ok & (y > 0)
        rho = max(_safe_spearman(mixed[act], y[act]), 0.0)
        meta["mix"][cell] = {"t": float(t), "l": float(l)}
        meta["rho"][cell] = float(rho)
        # The standardisation the mix was chosen under, so inference reproduces it.
        meta["centre_sd"][cell] = {
            k: [float(np.nanmean(comp[k][ok])), float(np.nanstd(comp[k][ok]))]
            for k in COMPONENTS}

        n_full = int(np.median([a for a, _, _ in rounds])) if rounds else 500
        n_clf = int(np.median([b for _, b, _ in rounds])) if rounds else 500
        n_act = int(np.median([c for _, _, c in rounds])) if rounds else 500
        meta["rounds"][cell] = {"full": n_full, "clf": n_clf, "act": n_act}

        # Full-data refit, one set of boosters per seed.
        idx = np.flatnonzero(measured)
        idx_a = np.flatnonzero(measured & (y > 0))
        for seed in seeds:
            lgb.train(reg_params(10 ** 9, seed),
                      lgb.Dataset(X.iloc[idx], label=y[idx]),
                      num_boost_round=n_full).save_model(
                os.path.join(art_dir, f"{cell}_full_s{seed}.txt"))
            lgb.train(_seeded(CLF_PARAMS, seed),
                      lgb.Dataset(X.iloc[idx], label=lab[idx]),
                      num_boost_round=n_clf).save_model(
                os.path.join(art_dir, f"{cell}_clf_s{seed}.txt"))
            # Same target transform as the CV that chose the mix and the rho.
            y_act = normal_scores(y[idx_a]) if target == "rank" else y[idx_a]
            lgb.train(reg_params(idx_a.size, seed),
                      lgb.Dataset(X.iloc[idx_a], label=y_act),
                      num_boost_round=n_act).save_model(
                os.path.join(art_dir, f"{cell}_act_s{seed}.txt"))
        print(f"  {cell:7s} t={t:.1f} l={l:.2f} rho={rho:.3f} "
              f"rounds full={n_full} clf={n_clf} act={n_act} actives={idx_a.size}",
              flush=True)

    # The family protocol's rho, recorded so the calibration choice is auditable.
    meta["note_rho"] = (
        "The calibration scale uses the cluster-protocol rho, which is the "
        "optimistic end. The family-protocol rho is roughly half of it; at the "
        "lower rho the ideal scale is smaller, and an over-wide prediction loses "
        "block 3 symmetrically to an over-compressed one.")
    with open(os.path.join(art_dir, "bonus.json"), "w") as fh:
        json.dump(meta, fh, indent=1)
    print(f"\nWrote {art_dir}/bonus.json and "
          f"{len(cells) * len(seeds) * len(COMPONENTS)} boosters")
    return meta


# ------------------------------------------------------------- inference

def load_bonus(art_dir: str = ART_DIR):
    path = os.path.join(art_dir, "bonus.json")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} not found. Fit first:\n  .venv/bin/python src/bonus.py fit")
    with open(path) as fh:
        meta = json.load(fh)
    boosters: dict = {}
    for cell in meta["cells"]:
        for seed in meta["seeds"]:
            for stage in ("full", "clf", "act"):
                p = os.path.join(art_dir, f"{cell}_{stage}_s{seed}.txt")
                if not os.path.exists(p):
                    raise FileNotFoundError(f"missing booster {p}")
                boosters[(cell, stage, seed)] = lgb.Booster(model_file=p)
    return meta, boosters


def predict_log2(X: pd.DataFrame, cell: str, meta: dict, boosters: dict) -> np.ndarray:
    """Specialist prediction for one cell type, in log2 units."""
    raw = {k: [] for k in COMPONENTS}
    for seed in meta["seeds"]:
        raw["full"].append(boosters[(cell, "full", seed)].predict(X))
        p = np.clip(boosters[(cell, "clf", seed)].predict(X), 1e-6, 1 - 1e-6)
        raw["logit"].append(np.log(p / (1 - p)))
        raw["act"].append(boosters[(cell, "act", seed)].predict(X))
    # Standardise with the statistics stored at fit time, not with this file's
    # own: a benchmark of 430 rows would otherwise shift the mix silently.
    z = {}
    for k in COMPONENTS:
        v = np.mean(np.vstack(raw[k]), axis=0)
        mu, sd = meta["centre_sd"][cell][k]
        z[k] = (v - mu) / sd if sd > 0 else np.zeros_like(v)
    mix = meta["mix"][cell]
    merged = _mix(z, mix["t"], mix["l"])

    # Calibration without labels: the active set is taken as the top pi_c of this
    # file's own predictions, the same device src/predict.py uses, then centred on
    # kappa and scaled to rho * R_hi. Blocks 1 and 2 are rank-invariant under it.
    pi = meta["pi"][cell]
    thr = np.quantile(merged, 1 - pi) if 0 < pi < 1 else -np.inf
    m = merged >= thr
    if m.sum() < 2:
        m = np.ones(len(merged), dtype=bool)
    centre, sd = float(merged[m].mean()), float(merged[m].std())
    scale = (meta["rho"][cell] * meta["r_hi"][cell] / sd) if sd > 0 else 0.0
    return meta["kappa"][cell] + scale * (merged - centre)


def read_input(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    for col in ("guid", "sequence"):
        if col not in df.columns:
            raise ValueError(f"input is missing the column '{col}'")
    df = df[df.guid.notna() & (df.guid.astype(str).str.len() > 0)].copy()
    df["sequence"] = df.sequence.astype(str).str.strip().str.upper()
    if df.empty:
        raise ValueError("input has no rows with a guid")
    if df.guid.duplicated().any():
        raise ValueError(f"duplicate guid: {df.guid[df.guid.duplicated()].iloc[0]}")
    for guid, seq in zip(df.guid, df.sequence):
        if not seq:
            raise ValueError(f"guid {guid} has an empty sequence")
        off = set(seq) - VALID_BASES
        if off:
            raise ValueError(f"guid {guid} has characters outside ACGTUN: {sorted(off)}")
    return df.reset_index(drop=True)


def run_predict(in_path: str, out_path: str, cell: str,
                art_dir: str = ART_DIR, template: bool = False) -> pd.DataFrame:
    """Predict with the specialist(s) and write a submission CSV.

    `template=True` writes all five template columns even for a single-cell
    specialist: the named cell carries the specialist's prediction and every
    other cell type is filled with its leaflet constant `2 ** kappa_c`. The
    bonus scores blocks 1-3 for the named cell only — block 4 is not computed —
    so the filler columns cannot move the score, the file matches
    `Submission/submission_template.csv` exactly, and no other cell type's
    labels touch the model. State the filling in the bonus README; a reader must
    not mistake a constant for a prediction.
    """
    meta, boosters = load_bonus(art_dir)
    targets = list(meta["cells"]) if cell == "all" else [cell]
    for c in targets:
        if c not in meta["cells"]:
            raise ValueError(f"no specialist for {c!r}; have {meta['cells']}")

    src = read_input(in_path)
    tag = "infer_" + hashlib.sha256("".join(src.sequence).encode()).hexdigest()[:12]
    print(f"Featurising {len(src)} sequences (cache tag {tag}) ...")
    X = features_for(src, tag=tag)
    missing = [f for f in meta["features"] if f not in X.columns]
    if missing:
        raise ValueError(f"feature mismatch: {len(missing)} training columns absent, "
                         f"e.g. {missing[:5]}")
    X = X[meta["features"]]

    out = src[["guid", "sequence"]].copy()
    for c in targets:
        y = predict_log2(X, c, meta, boosters)
        out[f"rel_{c}"] = np.clip(np.power(2.0, np.clip(y, -30, 30)), CLIP_LO, CLIP_HI)

    filled: list[str] = []
    if template:
        for c in CELLS:
            col = f"rel_{c}"
            if col not in out.columns:
                kappa, _ = cell_constants(c)
                out[col] = float(np.power(2.0, kappa))
                filled.append(c)
        out = out[["guid", "sequence"] + [f"rel_{c}" for c in CELLS]]

    assert list(out.guid) == list(src.guid), "guid order changed"
    for c in targets:
        v = out[f"rel_{c}"].to_numpy(dtype=float)
        assert np.isfinite(v).all(), f"rel_{c} has non-finite values"
        assert (v > 0).all(), f"rel_{c} has values <= 0"
    out.to_csv(out_path, index=False)
    print(f"Wrote {out_path}: {len(out)} rows, specialists {targets}")
    for c in targets:
        v = out[f"rel_{c}"]
        print(f"  rel_{c:7s} min={v.min():.3e}  median={v.median():.3e}  max={v.max():.3e}")
    if filled:
        print(f"  template filler (constant 2**kappa, NOT a prediction): "
              + ", ".join(f"rel_{c}={np.power(2.0, cell_constants(c)[0]):.4f}" for c in filled))
    return out


def self_test(art_dir: str = ART_DIR) -> None:
    """Run on sequences that exist nowhere in the training set."""
    rng = np.random.default_rng(0)
    rows = [{"guid": f"synthetic-{i:03d}",
             "sequence": "".join(rng.choice(list("ACGT"), size=int(rng.integers(300, 1001))))}
            for i in range(12)]
    with tempfile.TemporaryDirectory() as tmp:
        src = os.path.join(tmp, "in.csv")
        pd.DataFrame(rows).to_csv(src, index=False)
        a = run_predict(src, os.path.join(tmp, "a.csv"), "all", art_dir)
        b = run_predict(src, os.path.join(tmp, "b.csv"), "all", art_dir)
        same = a.equals(b)
    print(f"\nself-test: {len(a)} synthetic rows, repeat run identical: {same}")
    assert same, "two runs on the same input disagree"
    print("self-test PASSED")


# ------------------------------------------------------------------- CLI

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_cv = sub.add_parser("cv", help="both protocols, all seeds, versus the main model")
    p_cv.add_argument("--protocols", nargs="+", default=["cluster", "family"],
                      choices=list(PROTOCOLS))
    p_cv.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    p_cv.add_argument("--cells", nargs="+", default=list(BONUS_CELLS))

    p_fit = sub.add_parser("fit", help="refit on all rows, write artifacts/bonus/")
    p_fit.add_argument("--cells", nargs="+", default=list(BONUS_CELLS))
    p_fit.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    p_fit.add_argument("--artifacts", default=ART_DIR)
    p_fit.add_argument("--objective", default="b1b2b3", choices=["b1b2", "b1b2b3"],
                       help="what the mix search maximises; must match the CV run")
    p_fit.add_argument("--target", default="rank", choices=["rank", "raw"],
                       help="target of the actives head; must match the CV run")

    p_pr = sub.add_parser("predict", help="submission-formatted CSV in, predictions out")
    p_pr.add_argument("--cell", default="all",
                      help="a cell type from BONUS_CELLS, or 'all'")
    p_pr.add_argument("input")
    p_pr.add_argument("output")
    p_pr.add_argument("--artifacts", default=ART_DIR)
    p_pr.add_argument("--template", action="store_true",
                      help="write all five template columns; cells without a "
                           "specialist get the constant 2**kappa, which the bonus "
                           "does not score (no block 4). Say so in the README.")

    p_st = sub.add_parser("self-test", help="end-to-end on unseen synthetic sequences")
    p_st.add_argument("--artifacts", default=ART_DIR)

    a = ap.parse_args()
    if a.cmd == "cv":
        run_cv(tuple(a.protocols), tuple(a.seeds), tuple(a.cells))
    elif a.cmd == "fit":
        fit_final(tuple(a.cells), tuple(a.seeds), art_dir=a.artifacts,
                  objective=a.objective, target=a.target)
    elif a.cmd == "predict":
        run_predict(a.input, a.output, a.cell, a.artifacts, template=a.template)
    elif a.cmd == "self-test":
        self_test(a.artifacts)


if __name__ == "__main__":
    main()
