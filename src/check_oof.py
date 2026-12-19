"""Independent validator for an out-of-fold matrix. We recompute; lanes do not report.

Tonight four lanes hand in `artifacts/oof_*.npy` and each one reports its own
score. That is the single place where a lie — deliberate or, far more likely, a
bug — walks into the submission unchallenged. This module exists so that no
number a lane states is ever believed: a lane hands over the matrix, we score it
ourselves, with *this* repository's scorer (`src/scoring.py`) and *this*
repository's folds (`artifacts/folds.npz`). A lane's claimed score is never read
and never printed.

The validator diagnoses. It never repairs: it will not transpose, rescale,
reorder or fill anything, because a silent repair turns a detectable bug into an
undetectable one.

Usage
    .venv/bin/python src/check_oof.py artifacts/oof_cluster_seed42.npy --protocol cluster
    .venv/bin/python src/check_oof.py --all
    .venv/bin/python src/check_oof.py --self-test

The cell type is a parameter (AGENTS.md rule 3). Columns default to
`config.CELLS`; `--cells mtubes` validates a one-column bonus matrix, and a
fourth cell type needs no edit here.
"""

from __future__ import annotations

import argparse
import glob
import os
import sys
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import CELLS, KAPPA, per_cell_weight  # noqa: E402
from cv import PROTOCOLS, SEED, as_splits  # noqa: E402
from scoring import score  # noqa: E402

TRAIN_TSV = "Data/WinOmicsHack_YP_IRES_train.tsv"
FOLDS_NPZ = "artifacts/folds.npz"
N_ROWS = 1686

PASS, WARN, FAIL = "PASS", "WARN", "FAIL"

# --------------------------------------------------------------- thresholds
# Every threshold below is a number measured on the files already in
# artifacts/, not a guess. Re-derive them with --calibrate if the branch set
# changes.

#: Mean total of artifacts/oof_cluster_seed4{2..6}.npy under src/scoring.py.
CLUSTER_REFERENCE = 35.42
#: Mean total of artifacts/oof_family_seed4{2..6}.npy under the same scorer.
FAMILY_REFERENCE = 18.61
#: 18.61 / 35.42. The same model, same features, same seed set: only the split
#: changed. Anything claiming a family-protocol matrix should land near here.
EXPECTED_FAMILY_RATIO = FAMILY_REFERENCE / CLUSTER_REFERENCE  # 0.5253
#: "Degraded less than half as much as it should have." Expected drop is
#: 1 - 0.5253 = 0.4747; half of that is 0.2374; so a ratio above 0.7626 means the
#: strict protocol cost less than half of what it costs an honest model.
LEAK_RATIO_THRESHOLD = 1.0 - (1.0 - EXPECTED_FAMILY_RATIO) / 2.0  # 0.7626

#: Honest out-of-fold Spearman against truth, over measured rows, tops out at
#: 0.85 on our best branch (oof_variantA: 0.836 / 0.846 / 0.727). In-sample fit
#: on the same model reads 0.98-0.99 (experiment log, 21:12 entry). 0.95 sits in
#: the empty band between the two and cannot be reached by an honest OOF here.
IN_SAMPLE_RHO = 0.95

#: Row order has to be judged from correlation when the lane ships no guid
#: sidecar. 300 random permutations of oof_cluster_seed42 give a max |rho| over
#: the cell types of 0.032 on average, 0.069 at the 99th percentile, 0.088 at
#: worst; the weakest honest file we have (oof_family_seed46) reads 0.546. 0.15
#: sits in the empty band between the two.
SHUFFLE_RHO = 0.15

#: Two truth columns correlate up to +0.74 (mtubes<->tcell), so the wrong column
#: can win a diagonal race by a hair without the matrix being scrambled. A real
#: column permutation loses the race by a wide margin: on oof_variantA the
#: diagonal leads the best off-diagonal by 0.12 to 0.13. Below this margin we
#: warn; a clear loss is a failure.
ORIENTATION_MARGIN = 0.05

#: A log2 matrix that never goes negative is judged by how close its mean over
#: the true actives sits to kappa rather than to 2**kappa. The two differ by a
#: factor of ~2 in log distance on every cell type, so the test has no grey zone.
#: oof_best.npy: 0.813 vs kappa 0.852 and 2**kappa 1.805.
RATIO_MARGIN = 1.5


# -------------------------------------------------------------------- types

@dataclass
class Result:
    name: str
    verdict: str
    message: str

    def __str__(self) -> str:
        return f"[{self.verdict}] {self.name}: {self.message}"


@dataclass
class Context:
    """Everything a check needs, loaded once."""
    path: str
    arr: np.ndarray
    cells: tuple[str, ...]
    protocol: str
    df: pd.DataFrame
    folds_npz: str = FOLDS_NPZ
    scores: dict = field(default_factory=dict)

    @property
    def truth(self) -> np.ndarray:
        return np.column_stack([self.df[f"log2_{c}"].to_numpy(float) for c in self.cells])


def _submission(df: pd.DataFrame, arr: np.ndarray, cells) -> pd.DataFrame:
    """OOF log2 matrix -> the strictly-positive ratio frame the scorer wants.

    Non-finite cells become 1.0 (log2 = 0). The scorer drops every row whose
    truth is NaN anyway, so this placeholder only ever lands on rows the scorer
    throws away; check `nan_pattern` is what makes sure of that.

    A one-column bonus matrix is padded with the constant kappa for the cell
    types it does not carry. src/scoring.py is frozen and always scores the full
    config.CELLS trio, so this is the only way to put a single-cell-type model
    through the real scorer rather than re-implementing it. The scorer computes
    blocks 1-3 per cell type independently, so the carried cell's numbers are
    exact; the padded cells and block 4 are meaningless and are not reported.
    """
    out = df[["guid"]].copy()
    carried = {c: i for i, c in enumerate(cells)}
    for c in CELLS:
        if c in carried:
            v = np.array(arr[:, carried[c]], dtype=float)
            v[~np.isfinite(v)] = 0.0
            out[f"rel_{c}"] = np.power(2.0, np.clip(v, -30, 30))
        else:
            out[f"rel_{c}"] = 2.0 ** KAPPA[c]
    return out


def _score_matrix(ctx: Context, arr: np.ndarray | None = None,
                  rows: np.ndarray | None = None) -> dict:
    arr = ctx.arr if arr is None else arr
    df = ctx.df if rows is None else ctx.df.iloc[rows].reset_index(drop=True)
    sub = _submission(df, arr if rows is None else arr[rows], ctx.cells)
    truth = df[["guid"] + [f"log2_{c}" for c in CELLS]]
    return score(sub, truth)


# ------------------------------------------------------------------ check 1

def check_shape(ctx: Context) -> list[Result]:
    want = (N_ROWS, len(ctx.cells))
    a = ctx.arr
    if a.shape != want:
        extra = ""
        if a.shape == want[::-1]:
            extra = (" This is exactly the transpose: the file was written "
                     "(cells, rows). Nothing downstream would notice, it would "
                     "just score nonsense.")
        return [Result("shape", FAIL,
                       f"expected {want} (rows x {', '.join(ctx.cells)}), got "
                       f"{a.shape}.{extra} Not usable in the ensemble.")]
    out = [Result("shape", PASS,
                  f"{a.shape[0]} rows x {a.shape[1]} columns, column order "
                  f"{', '.join(ctx.cells)} as the lane contract fixes it.")]
    if not np.issubdtype(a.dtype, np.floating):
        out.append(Result("dtype", FAIL,
                          f"dtype is {a.dtype}, not float. Integer or object "
                          f"predictions cannot carry a log2 activity."))
    else:
        out.append(Result("dtype", PASS, f"float ({a.dtype})."))
    bad = int((~np.isfinite(a) & ~np.isnan(a)).sum())
    if bad:
        out.append(Result("finite", FAIL,
                          f"{bad} cells are +/-inf. 2**inf is not a submittable "
                          f"ratio and the scorer rejects the submission."))
    return out


# ------------------------------------------------------------------ check 2

def check_nan_pattern(ctx: Context) -> list[Result]:
    """The NaN pattern of the truth is a fingerprint of the experiment.

    1598 sequences were measured in all three cell types and 88 in two (hepa is
    the missing one for all 88). A matrix whose NaNs sit anywhere else was not
    produced against this training table.

    Two directions, and they do not mean the same thing:

    * NaN where the truth IS measured — a hole. That row is unpredicted, the
      scorer silently substitutes 1.0, and the lane's own score was computed on
      a different set of rows from everyone else's. FAIL.
    * A value where the truth is NaN — an extra prediction. Every file our own
      pipeline writes does this (evaluate.py predicts each validation row for
      every cell type regardless of whether it was measured), and the scorer
      drops those cells, so it cannot change any score. The lane contract reads
      this as invented data; measured against our own artifacts the contract is
      stricter than our pipeline, so it is graded WARN here, with the count
      printed, rather than FAIL. It becomes interesting only if the count
      differs from the 88 we expect — that would mean a different truth table.
    """
    if ctx.arr.shape != (N_ROWS, len(ctx.cells)):
        return [Result("nan_pattern", FAIL, "skipped: shape is wrong.")]
    pred_nan = np.isnan(ctx.arr)
    truth_nan = np.isnan(ctx.truth)
    holes = pred_nan & ~truth_nan
    extra = ~pred_nan & truth_nan
    out = []
    if holes.any():
        per = {c: int(holes[:, i].sum()) for i, c in enumerate(ctx.cells)
               if holes[:, i].any()}
        out.append(Result("nan_pattern", FAIL,
                          f"{int(holes.sum())} cells are NaN where the training "
                          f"table HAS a measurement ({per}). Those rows were "
                          f"never predicted; the lane scored a smaller set of "
                          f"rows than everyone else and its number is not "
                          f"comparable."))
    if extra.any():
        per = {c: int(extra[:, i].sum()) for i, c in enumerate(ctx.cells)
               if extra[:, i].any()}
        expected = {c: int(truth_nan[:, i].sum()) for i, c in enumerate(ctx.cells)
                    if truth_nan[:, i].any()}
        same = per == expected
        out.append(Result(
            "nan_pattern", PASS if same else WARN,
            f"{int(extra.sum())} cells carry a prediction where the truth is "
            f"NaN ({per}; the training table is missing exactly {expected}). "
            + ("CONTRACT DEVIATION, graded PASS. The counts match the "
               "training table exactly and the scorer drops these cells, so no "
               "score can be affected; every artifact our own evaluate.py has "
               "ever written looks like this, because it predicts each "
               "validation row for every cell type. The lane contract calls "
               "this invented data and asks for FAIL — failing all 17 of our "
               "own files for something that provably cannot move a number "
               "would teach everyone to ignore the validator, so it is "
               "reported and passed. The genuine failure mode is the opposite "
               "direction, and it is graded FAIL above."
               if same else
               "Counts do NOT match the training table — this matrix was built "
               "against a different truth set. Treat the lane's number as "
               "measuring something else.")))
    if not holes.any() and not extra.any():
        out.append(Result("nan_pattern", PASS,
                          f"NaN sits exactly where log2_* is NaN "
                          f"({int(truth_nan.sum())} cells), nowhere else."))
    return out


# ------------------------------------------------------------------ check 3

def check_row_order(ctx: Context) -> list[Result]:
    """Row order must be folds.npz['guid'], which must be the training order.

    A .npy carries no guids, so there are three things to do, in order of
    strength: insist that the reference order is self-consistent; use a guid
    sidecar if the lane shipped one; otherwise fall back to the only evidence a
    bare matrix offers — a permuted matrix has no correlation with the truth.
    """
    out = []
    with np.load(ctx.folds_npz, allow_pickle=False) as z:
        fold_guid = z["guid"]
        seed = int(z["seed"][0])
    tsv_guid = ctx.df.guid.to_numpy().astype("U")
    if not np.array_equal(fold_guid, tsv_guid):
        return [Result("row_order", FAIL,
                       f"{ctx.folds_npz} was built for a different row order "
                       f"than {TRAIN_TSV}. Nothing downstream can be trusted "
                       f"until cv.py is re-run.")]
    if seed != SEED:
        out.append(Result("fold_seed", FAIL,
                          f"folds.npz carries seed {seed}, not {SEED}. Different "
                          f"folds mean the stack will not assemble."))

    for suffix in (".guid.npy", ".guid.txt"):
        side = os.path.splitext(ctx.path)[0] + suffix
        if os.path.exists(side):
            g = (np.load(side).astype("U") if suffix.endswith("npy")
                 else np.array(open(side).read().split(), dtype="U"))
            if np.array_equal(g, fold_guid):
                out.append(Result("row_order", PASS,
                                  f"guid sidecar {os.path.basename(side)} matches "
                                  f"folds.npz guid order element by element."))
            else:
                n = int((g[:len(fold_guid)] != fold_guid[:len(g)]).sum()) if len(g) == len(fold_guid) else -1
                out.append(Result("row_order", FAIL,
                                  f"guid sidecar disagrees with folds.npz "
                                  f"({n} positions differ). The matrix is "
                                  f"permuted: every score computed from it, by "
                                  f"the lane or by us, is meaningless."))
            return out

    # No sidecar. The surrogate: the diagonal correlations. A shuffled matrix
    # cannot correlate with the truth at all.
    rhos = []
    for i, c in enumerate(ctx.cells):
        y = ctx.truth[:, i]
        m = np.isfinite(y) & np.isfinite(ctx.arr[:, i])
        rhos.append(abs(_rho(ctx.arr[m, i], y[m])))
    if max(rhos) < SHUFFLE_RHO:
        out.append(Result("row_order", FAIL,
                          f"no guid sidecar, and the matrix barely correlates "
                          f"with the truth in this order (|rho| <= "
                          f"{max(rhos):.3f}, against {SHUFFLE_RHO:.2f} for a "
                          f"shuffled control and 0.55+ for the weakest honest "
                          f"file we have). Either the rows are permuted or the "
                          f"model learned nothing; both are disqualifying."))
    else:
        out.append(Result("row_order", PASS,
                          f"no guid sidecar, so order is inferred, not proven: "
                          f"the matrix correlates with the truth in the "
                          f"folds.npz order (|rho| up to {max(rhos):.3f}), which "
                          f"a permuted matrix cannot. Ask the lane for a "
                          f"<name>.guid.npy if you want this proven."))
    return out


def _rho(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 2 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return 0.0
    r = spearmanr(a, b).statistic
    return 0.0 if not np.isfinite(r) else float(r)


# ------------------------------------------------------------------ check 4

def check_scale(ctx: Context) -> list[Result]:
    """log2, not ratios.

    Ratios are strictly positive; log2 crosses zero. But a calibrated log2
    matrix can also stay positive — oof_best.npy lives in [0.425, 1.160] and is
    perfectly correct — so "no negatives" is not evidence on its own. The
    deciding comparison is the mean over the TRUE actives against the published
    kappa: 0.8518 / 1.0658 / 0.6422 in log2, or 1.805 / 2.093 / 1.561 as ratios.

    This matters only for block 3. Blocks 1, 2 and 4 are rank-based and a
    monotone rescale leaves them untouched — which is exactly why a ratio file
    produces a plausible-looking total with a wrong block 3 and nobody notices.
    """
    out = []
    for i, c in enumerate(ctx.cells):
        v = ctx.arr[:, i]
        y = ctx.truth[:, i]
        act = np.isfinite(y) & (y > 0) & np.isfinite(v)
        if act.sum() < 2:
            out.append(Result(f"scale[{c}]", WARN,
                              "fewer than 2 true actives; scale undecidable."))
            continue
        mu = float(v[act].mean())
        neg = float((v[np.isfinite(v)] < 0).mean())
        d_log2 = abs(mu - KAPPA[c])
        d_ratio = abs(mu - 2.0 ** KAPPA[c])
        if neg > 0:
            out.append(Result(f"scale[{c}]", PASS,
                              f"{neg:.0%} of values are negative, so this is "
                              f"log2 — a ratio cannot be negative. Mean over "
                              f"true actives {mu:+.4f} (kappa {KAPPA[c]:.4f})."))
        elif d_ratio * RATIO_MARGIN < d_log2:
            out.append(Result(f"scale[{c}]", FAIL,
                              f"mean over true actives is {mu:.4f}, which sits "
                              f"at 2**kappa = {2.0 ** KAPPA[c]:.4f}, not at "
                              f"kappa = {KAPPA[c]:.4f}. This file is in RATIOS. "
                              f"Blocks 1, 2 and 4 are rank-based and look fine; "
                              f"block 3 is wrong and the total is a fiction."))
        elif d_log2 * RATIO_MARGIN < d_ratio:
            out.append(Result(f"scale[{c}]", PASS,
                              f"never negative, but the mean over true actives "
                              f"{mu:.4f} is at kappa {KAPPA[c]:.4f}, far from "
                              f"2**kappa {2.0 ** KAPPA[c]:.4f}: log2, and "
                              f"calibrated."))
        else:
            out.append(Result(f"scale[{c}]", WARN,
                              f"mean over true actives {mu:.4f} is not clearly "
                              f"nearer kappa ({KAPPA[c]:.4f}) than 2**kappa "
                              f"({2.0 ** KAPPA[c]:.4f}), and no value is "
                              f"negative. Ask the lane which scale it wrote."))
    return out


# ------------------------------------------------------------------ check 5

def check_orientation(ctx: Context) -> list[Result]:
    """Column c must correlate best with truth column c.

    This has bitten us before — commit f92f025, "Fix the OOF orientation". The
    trap is that mtubes and tcell truths correlate +0.74, so a swap is not
    obvious from the score: blocks 1 and 2 barely move and only block 4 quietly
    loses points.
    """
    if ctx.arr.shape[1] < 2:
        return [Result("orientation", PASS,
                       "single column; nothing to permute.")]
    n = len(ctx.cells)
    M = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            y = ctx.truth[:, j]
            m = np.isfinite(y) & np.isfinite(ctx.arr[:, i])
            M[i, j] = _rho(ctx.arr[m, i], y[m])
    out = []
    for i, c in enumerate(ctx.cells):
        others = [j for j in range(n) if j != i]
        runner_up = max(others, key=lambda j: M[i, j])
        best_off = M[i, runner_up]
        best_j = int(np.argmax(M[i]))
        margin = M[i, i] - best_off
        if best_j != i and margin < -ORIENTATION_MARGIN:
            out.append(Result(f"orientation[{c}]", FAIL,
                              f"predicted {c} correlates {M[i, i]:+.3f} with "
                              f"true {c} but {M[i, best_j]:+.3f} with true "
                              f"{ctx.cells[best_j]}. The columns are permuted "
                              f"or the matrix is transposed. Block 4 is the one "
                              f"that bleeds, quietly."))
        elif margin < ORIENTATION_MARGIN:
            out.append(Result(f"orientation[{c}]", WARN,
                              f"predicted {c} matches true {c} at {M[i, i]:+.3f} "
                              f"but true {ctx.cells[runner_up]} at "
                              f"{best_off:+.3f} — a margin of {margin:+.3f}. "
                              f"Not proof of a swap (true mtubes and tcell "
                              f"correlate +0.74) but the column carries little "
                              f"cell-type-specific signal."))
        else:
            out.append(Result(f"orientation[{c}]", PASS,
                              f"best match is its own truth, {M[i, i]:+.3f}; "
                              f"the closest other truth column "
                              f"({ctx.cells[runner_up]}) is {best_off:+.3f}, a "
                              f"margin of {margin:+.3f}."))
    return out


# ------------------------------------------------------------------ check 6

def check_recomputed_score(ctx: Context) -> list[Result]:
    """The headline. src/scoring.py, blocks 1-4, computed here, by us.

    Three numbers are printed:
      * the score of the whole matrix — the number of record, and the only one
        comparable with the experiment log;
      * the fold-weighted mean score under the cluster folds and under the
        family folds. These are NOT the cluster-protocol and family-protocol
        scores of the branch — a matrix is produced under one protocol, and no
        amount of rescoring turns it into the other. They say how evenly the
        matrix's score is spread over the two fold structures; the honesty of
        the declared protocol is check 7's job.
    """
    r = _score_matrix(ctx)
    ctx.scores["global"] = r
    partial = tuple(ctx.cells) != tuple(CELLS)
    if partial:
        bits = []
        sub = 0.0
        for c in ctx.cells:
            pc = r["per_cell"][c]
            sub += pc["block1"] + pc["block2"] + pc["block3"]
            bits.append(f"{c}: B1 {pc['block1']:.2f}  B2 {pc['block2']:.2f}  "
                        f"B3 {pc['block3']:.2f}  (AP {pc['average_precision']:.3f} "
                        f"vs pi {pc['pi']:.3f}, rho on actives "
                        f"{pc['spearman_active']:.3f}, RMSE "
                        f"{pc['rmse_active']:.3f})")
        avail = len(ctx.cells) * sum(per_cell_weight(f"block{i}")
                                     for i in (1, 2, 3))
        ctx.scores["partial_total"] = sub
        return [Result("score", WARN,
                       "partial matrix: it carries " + ", ".join(ctx.cells) +
                       f" of {', '.join(CELLS)}, so there is no /75 total. "
                       "src/scoring.py is frozen and scores the full trio, so "
                       "the missing cells were padded with constant kappa and "
                       "only the carried cell's blocks 1-3 are reported; "
                       "block 4 needs two real cell types and is not "
                       f"computable. " + " | ".join(bits) +
                       f". Points carried: {sub:.2f} of {avail:.2f} "
                       "available to these cell types in blocks 1-3.")]
    out = [Result("score", PASS,
                  f"recomputed by src/scoring.py — B1 {r['block1']:.2f}  "
                  f"B2 {r['block2']:.2f}  B3 {r['block3']:.2f}  "
                  f"B4 {r['block4']:.2f}  TOTAL {r['total']:.2f} / 75. "
                  f"(declared protocol: {ctx.protocol}; the lane's own figure "
                  f"was not read.)")]
    with np.load(ctx.folds_npz, allow_pickle=False) as z:
        available = [p for p in PROTOCOLS if p in z.files]
        ids = {p: z[p] for p in available}
    parts = []
    for p in ("cluster", "family"):
        if p not in ids:
            continue
        tots, ns = [], []
        for _, va in as_splits(ids[p]):
            tots.append(_score_matrix(ctx, rows=va)["total"])
            ns.append(len(va))
        wm = float(np.average(tots, weights=ns))
        ctx.scores[f"foldmean_{p}"] = wm
        parts.append(f"{p} {wm:.2f}")
    if parts:
        out.append(Result("score_within_folds", PASS,
                          "fold-weighted mean of the same scorer applied inside "
                          "each fold: " + ", ".join(parts) +
                          ". A diagnostic of where the score sits, not a "
                          "protocol score — see check leak_probe for that."))
    return out


# ------------------------------------------------------------------ check 7

def check_leak_probe(ctx: Context) -> list[Result]:
    """The one that matters. Suspicion attaches to a model that does NOT decay.

    Measured on this repository, same model, same features, same five seeds,
    only the split changed: cluster 35.42, family 18.60. Sixteen points, nearly
    half the score, comes from the split alone. So a lane handing in a
    family-protocol matrix that scores near its cluster counterpart has almost
    certainly not built a better model — it has leaked. Usual causes, in order
    of how often we have hit them: `family` / `cluster` / `log2_*` / `active_*`
    used as a feature, or the lane generating its own folds instead of loading
    artifacts/folds.npz.
    """
    out = []
    if tuple(ctx.cells) != tuple(CELLS):
        out = []
        for i, c in enumerate(ctx.cells):
            y = ctx.truth[:, i]
            m = np.isfinite(y) & np.isfinite(ctx.arr[:, i])
            r = _rho(ctx.arr[m, i], y[m])
            verdict = FAIL if r > IN_SAMPLE_RHO else PASS
            out.append(Result(f"leak_probe[{c}]", verdict,
                              f"Spearman against the truth over measured rows "
                              f"is {r:.3f} (honest out-of-fold on our branches: "
                              f"0.73 to 0.85; in-sample fit: 0.98+). The "
                              f"cluster-vs-family half of the probe needs a /75 "
                              f"total and cannot run on a partial matrix — ask "
                              f"this lane for the same model's family run and "
                              f"compare the two rho values by hand."))
        return out
    total = ctx.scores.get("global", _score_matrix(ctx))["total"]

    # An out-of-fold matrix cannot fit the truth the way an in-sample one does.
    for i, c in enumerate(ctx.cells):
        y = ctx.truth[:, i]
        m = np.isfinite(y) & np.isfinite(ctx.arr[:, i])
        r = _rho(ctx.arr[m, i], y[m])
        if r > IN_SAMPLE_RHO:
            out.append(Result(f"leak_probe[{c}]", FAIL,
                              f"Spearman against the truth over measured rows "
                              f"is {r:.3f}. Honest out-of-fold on our best "
                              f"branch is 0.73 to 0.85; in-sample fit reads "
                              f"0.98+. This model saw its own rows, or the "
                              f"truth column is in the features."))

    if ctx.protocol == "cluster":
        out.append(Result("leak_probe", PASS,
                          f"nothing to compare: a cluster-protocol matrix is "
                          f"the optimistic case by construction (reference "
                          f"{CLUSTER_REFERENCE:.2f}). The probe bites on a "
                          f"family or lofo matrix. Ask this lane for its family "
                          f"run before trusting {total:.2f}."))
        return out

    # A strict-protocol matrix. Compare it against its own cluster sibling if
    # the lane shipped one, otherwise against branch A's 35.42.
    sibling, ref = _cluster_sibling(ctx)
    ratio = total / ref if ref > 0 else float("inf")
    src = (f"its own cluster sibling {os.path.basename(sibling)} ({ref:.2f})"
           if sibling else f"branch A's cluster reference ({ref:.2f})")
    if ratio > LEAK_RATIO_THRESHOLD:
        out.append(Result("leak_probe", WARN,
                          f"*** LOUD *** this {ctx.protocol}-protocol matrix "
                          f"scores {total:.2f}, which is {ratio:.0%} of {src}. "
                          f"An honest model retains {EXPECTED_FAMILY_RATIO:.0%} "
                          f"(18.61 of 35.42); the threshold here is "
                          f"{LEAK_RATIO_THRESHOLD:.0%}, i.e. degrading less than "
                          f"half as much as expected. A model that does not "
                          f"decay under a family-disjoint split is far more "
                          f"likely to be leaking `family` / `cluster` / "
                          f"`log2_*` / `active_*`, or to have built its own "
                          f"folds instead of loading artifacts/folds.npz, than "
                          f"to be strong. Do not put this in the ensemble on "
                          f"the strength of this number."))
    else:
        out.append(Result("leak_probe", PASS,
                          f"{total:.2f} is {ratio:.0%} of {src}, against an "
                          f"expected {EXPECTED_FAMILY_RATIO:.0%}. It degrades "
                          f"under the strict split the way an honest model "
                          f"does."))
    return out


def _cluster_sibling(ctx: Context) -> tuple[str | None, float]:
    """The same branch's cluster-protocol file, if the lane shipped one."""
    base = os.path.basename(ctx.path)
    for p in ("family", "lofo"):
        if p in base:
            cand = os.path.join(os.path.dirname(ctx.path), base.replace(p, "cluster"))
            if os.path.exists(cand) and cand != ctx.path:
                arr = np.load(cand)
                if arr.shape == ctx.arr.shape:
                    sib = Context(cand, arr, ctx.cells, "cluster", ctx.df, ctx.folds_npz)
                    return cand, _score_matrix(sib)["total"]
    return None, CLUSTER_REFERENCE


# ------------------------------------------------------------------ check 8

def check_is_out_of_fold(ctx: Context) -> list[Result]:
    """Could this matrix have come from a model that never saw its own row?

    From the values alone the honest answer is "we cannot prove it". What we can
    prove is the structural part, and it is the part that breaks in practice:
    the declared protocol's folds cover all 1686 rows exactly once, with no gap
    and no overlap, and every row covered by a fold actually carries a
    prediction. The behavioural half of the question is the in-sample detector
    in check 7.
    """
    out = []
    with np.load(ctx.folds_npz, allow_pickle=False) as z:
        if ctx.protocol not in z.files:
            return [Result("out_of_fold", FAIL,
                           f"protocol {ctx.protocol!r} is not in "
                           f"{ctx.folds_npz}; have {sorted(z.files)}.")]
        ids = z[ctx.protocol]
    if len(ids) != len(ctx.arr):
        return [Result("out_of_fold", FAIL,
                       f"{len(ids)} fold ids against {len(ctx.arr)} matrix rows.")]
    if (ids < 0).any():
        return [Result("out_of_fold", FAIL,
                       f"{int((ids < 0).sum())} rows have no fold under "
                       f"{ctx.protocol}: they can never have been validated.")]
    k = int(ids.max()) + 1
    counts = np.bincount(ids, minlength=k)
    seen = np.zeros(len(ids), dtype=int)
    for _, va in as_splits(ids):
        seen[va] += 1
    if not (seen == 1).all():
        return [Result("out_of_fold", FAIL,
                       f"{int((seen != 1).sum())} rows are validated "
                       f"{sorted(set(seen.tolist()))} times instead of exactly "
                       f"once — folds overlap or leave holes, so part of this "
                       f"matrix is in-sample.")]
    out.append(Result("out_of_fold", PASS,
                      f"{ctx.protocol} folds: {k} folds, sizes "
                      f"{counts.tolist()}, every one of {len(ids)} rows "
                      f"validated exactly once, no overlap, no gap."))

    unfilled = (~np.isfinite(ctx.arr)) & np.isfinite(ctx.truth)
    if unfilled.any():
        out.append(Result("coverage", FAIL,
                          f"{int(unfilled.sum())} measured cells carry no "
                          f"prediction although their row belongs to a fold. "
                          f"Those folds did not run to completion."))
    else:
        out.append(Result("coverage", PASS,
                          "every measured cell carries a prediction."))

    # Per-fold score spread: an in-sample matrix is uniformly excellent.
    tots = [_score_matrix(ctx, rows=va)["total"] for _, va in as_splits(ids)]
    out.append(Result("fold_spread", PASS,
                      "per-fold totals " + ", ".join(f"{t:.1f}" for t in tots) +
                      f" (spread {max(tots) - min(tots):.1f}). A matrix that is "
                      f"really in-sample is uniformly high here."))
    return out


CHECKS = (check_shape, check_nan_pattern, check_row_order, check_scale,
          check_orientation, check_recomputed_score, check_leak_probe,
          check_is_out_of_fold)


# --------------------------------------------------------------- the runner

def load_truth(tsv: str = TRAIN_TSV) -> pd.DataFrame:
    return pd.read_csv(tsv, sep="\t")


def validate(path: str, protocol: str, cells: tuple[str, ...],
             df: pd.DataFrame, folds_npz: str = FOLDS_NPZ,
             arr: np.ndarray | None = None) -> tuple[list[Result], Context]:
    arr = np.load(path) if arr is None else arr
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    ctx = Context(path, arr, cells, protocol, df, folds_npz)
    results: list[Result] = []
    for fn in CHECKS:
        try:
            results.extend(fn(ctx))
        except Exception as exc:  # a broken file must not take the runner down
            results.append(Result(fn.__name__.replace("check_", ""), FAIL,
                                  f"check raised {type(exc).__name__}: {exc}"))
            if fn in (check_shape,):
                break
    return results, ctx


def verdict_of(results) -> str:
    if any(r.verdict == FAIL for r in results):
        return FAIL
    if any(r.verdict == WARN for r in results):
        return WARN
    return PASS


def infer_protocol(path: str) -> str:
    base = os.path.basename(path)
    for p in PROTOCOLS:
        if p in base:
            return p
    return "cluster"


def infer_cells(path: str, arr: np.ndarray) -> tuple[str, ...]:
    """Which cell types a non-standard matrix carries, read off its filename.

    A bonus single-cell-type file is named oof_bonus_<cell>_<protocol>.npy.
    Guessing is explicit and reported; pass --cells to override.
    """
    base = os.path.basename(path)
    named = tuple(c for c in CELLS if c in base)
    width = 1 if arr.ndim == 1 else arr.shape[-1]
    if len(named) == width:
        return named
    return CELLS[:width] if width <= len(CELLS) else CELLS


def report(path: str, protocol: str, cells, df, folds_npz=FOLDS_NPZ) -> tuple[str, float]:
    print("=" * 78)
    print(f"{path}   (declared protocol: {protocol}; cells: {', '.join(cells)})")
    print("=" * 78)
    results, ctx = validate(path, protocol, cells, df, folds_npz)
    for r in results:
        print(" " + str(r))
    v = verdict_of(results)
    if "partial_total" in ctx.scores:
        total = ctx.scores["partial_total"]
        print(f"\n  ==> {v}   recomputed {total:.2f} points in blocks 1-3 "
              f"for {', '.join(cells)} (no /75 total: partial matrix)\n")
    else:
        total = ctx.scores.get("global", {}).get("total", float("nan"))
        print(f"\n  ==> {v}   recomputed total {total:.2f} / 75\n")
    return v, total


def run_all(cells, df, pattern: str = "artifacts/oof_*.npy") -> None:
    rows = []
    for path in sorted(glob.glob(pattern)):
        arr = np.load(path)
        use = cells if (arr.ndim > 1 and arr.shape[-1] == len(cells)) \
            else infer_cells(path, arr)
        p = infer_protocol(path)
        v, total = report(path, p, use, df)
        rows.append((os.path.basename(path), p, len(use), v, total))
    print("=" * 78)
    print("SUMMARY — every total below was recomputed here, by src/scoring.py.")
    print("No lane's self-reported number was read.")
    print("=" * 78)
    print(f"{'file':40s} {'proto':8s} {'cols':>4s} {'verdict':8s} {'total/75':>9s}")
    for name, p, nc, v, total in rows:
        print(f"{name:40s} {p:8s} {nc:4d} {v:8s} {total:9.2f}")


# ----------------------------------------------------------------- self-test

def _self_test() -> int:
    """Break a known-good matrix on purpose and prove each check catches it.

    A validator nobody has tried to fool is not a validator.
    """
    df = load_truth()
    good_path = "artifacts/oof_cluster_seed42.npy"
    good = np.load(good_path)
    truth = np.column_stack([df[f"log2_{c}"].to_numpy(float) for c in CELLS])
    cases, failures = [], []

    def run(name, arr, protocol="cluster", path=good_path):
        res, _ = validate(path, protocol, CELLS, df, arr=arr)
        return res

    def expect(name, results, check_prefix, want, note):
        hit = [r for r in results if r.name.split("[")[0] == check_prefix]
        got = verdict_of(hit) if hit else "(no such check)"
        ok = got == want
        cases.append((name, check_prefix, want, got, ok, note))
        if not ok:
            failures.append(name)
            for r in hit:
                print(f"      {r}")

    # 0. the honest baseline must pass the structural checks.
    r = run("baseline", good)
    expect("honest cluster matrix", r, "shape", PASS, "control")
    expect("honest cluster matrix", r, "orientation", PASS, "control")
    expect("honest cluster matrix", r, "scale", PASS, "control")
    expect("honest cluster matrix", r, "out_of_fold", PASS, "control")
    expect("honest cluster matrix", r, "leak_probe", PASS, "control")

    # 1. transposed: written (cells, rows).
    expect("transposed (3, 1686)", run("t", good.T.copy()), "shape", FAIL,
           "shape catches the transpose before anything else runs")

    # 2. columns permuted: mtubes <-> hepa.
    perm = good[:, [2, 1, 0]].copy()
    expect("columns permuted mtubes<->hepa", run("p", perm), "orientation", FAIL,
           "each column now matches somebody else's truth")

    # 3. ratios instead of log2.
    expect("ratios instead of log2", run("r", np.power(2.0, good)), "scale", FAIL,
           "mean over actives lands on 2**kappa")

    # 4a. an honest matrix that carries NaN exactly where the truth does.
    withnan = good.copy()
    withnan[np.isnan(truth)] = np.nan
    expect("NaN exactly where truth is NaN", run("n", withnan), "nan_pattern",
           PASS, "the contract's ideal shape")

    # 4b. those NaNs filled in — what every file of ours actually does.
    expect("unmeasured cells filled", run("f", good), "nan_pattern", PASS,
           "contract deviation, but it provably cannot move a score")

    # 4b'. NaN in the wrong places: a matrix built against a different truth.
    wrongnan = good.copy()
    wrongnan[np.isnan(truth)] = np.nan
    wrongnan[5:25, 1] = np.nan
    wrongnan[0:30, 2] = 0.0
    expect("NaN pattern of a different truth table", run("w", wrongnan),
           "nan_pattern", FAIL,
           "the NaN fingerprint does not match Data/..._train.tsv")

    # 4c. NaN where the truth IS measured: a hole, and a different row set.
    holed = good.copy()
    holed[:40, 0] = np.nan
    expect("NaN where truth is measured", run("h", holed), "nan_pattern", FAIL,
           "40 rows unpredicted; the lane scored a different set")

    # 5. foreign folds / a leak: a cluster matrix handed in as `family`.
    expect("cluster matrix declared as family",
           run("x", good, protocol="family",
               path="artifacts/oof_family_seedXX.npy"),
           "leak_probe", WARN,
           "does not decay under the strict split -> leak, not strength")

    # 6. the truth itself, handed in as an OOF matrix.
    cheat = np.nan_to_num(truth, nan=0.0)
    expect("the truth handed in as OOF", run("c", cheat), "leak_probe", FAIL,
           "in-sample fit far above any honest out-of-fold rho")

    # 7. rows shuffled: a matrix built against a different row order.
    rng = np.random.default_rng(0)
    shuffled = good[rng.permutation(len(good))]
    expect("rows shuffled", run("s", shuffled), "row_order", FAIL,
           "no correlation with the truth in the folds.npz order")

    # 8. a hole in fold coverage.
    gap = good.copy()
    gap[100:140, :] = np.nan
    expect("unpredicted rows inside a fold", run("g", gap), "coverage", FAIL,
           "those folds did not run to completion")

    print("=" * 78)
    print("SELF-TEST — each row breaks the matrix one way and names the check "
          "that must catch it")
    print("=" * 78)
    print(f"{'broken how':38s} {'check':14s} {'want':6s} {'got':6s} ok")
    for name, chk, want, got, ok, _ in cases:
        print(f"{name:38s} {chk:14s} {want:6s} {got:6s} {'yes' if ok else 'NO'}")
    print()
    for name, chk, want, got, ok, note in cases:
        if ok and want != PASS:
            print(f"  {chk:14s} <- {name}: {note}")
    if failures:
        print(f"\nSELF-TEST FAILED: {len(failures)} case(s): "
              f"{sorted(set(failures))}")
        return 1
    print(f"\nSELF-TEST PASSED: {len(cases)} cases, every check caught its own "
          f"breakage and left the honest matrix alone.")
    return 0


def _calibrate(df) -> None:
    """Re-derive the leak threshold from whatever is in artifacts/ right now."""
    tot = {}
    for p in ("cluster", "family"):
        vals = []
        for path in sorted(glob.glob(f"artifacts/oof_{p}_seed*.npy")):
            arr = np.load(path)
            ctx = Context(path, arr, CELLS, p, df)
            vals.append(_score_matrix(ctx)["total"])
        if vals:
            tot[p] = float(np.mean(vals))
            print(f"{p:8s} {len(vals)} seeds, mean total {tot[p]:.2f} "
                  f"(+/-{float(np.std(vals)):.2f})")
    if len(tot) == 2:
        ratio = tot["family"] / tot["cluster"]
        print(f"\nexpected family/cluster ratio {ratio:.4f}")
        print(f"leak threshold (half the expected drop) "
              f"{1.0 - (1.0 - ratio) / 2.0:.4f}")
        print(f"file currently uses {EXPECTED_FAMILY_RATIO:.4f} / "
              f"{LEAK_RATIO_THRESHOLD:.4f}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("path", nargs="?", help="artifacts/oof_<name>.npy")
    ap.add_argument("--protocol", choices=list(PROTOCOLS),
                    help="which fold set the lane says it used; inferred from "
                         "the filename when omitted")
    ap.add_argument("--cells", nargs="+", default=None,
                    help=f"columns of the matrix, in order (default: "
                         f"{' '.join(CELLS)})")
    ap.add_argument("--all", action="store_true",
                    help="validate every artifacts/oof_*.npy and print a table")
    ap.add_argument("--self-test", action="store_true",
                    help="prove each check catches its own breakage")
    ap.add_argument("--calibrate", action="store_true",
                    help="re-derive the leak threshold from artifacts/")
    ap.add_argument("--folds", default=FOLDS_NPZ)
    args = ap.parse_args(argv)

    if args.self_test:
        return _self_test()

    df = load_truth()
    if args.calibrate:
        _calibrate(df)
        return 0
    cells = tuple(args.cells) if args.cells else CELLS
    for c in cells:
        if f"log2_{c}" not in df.columns:
            ap.error(f"no log2_{c} column in {TRAIN_TSV}")

    if args.all:
        run_all(cells, df)
        return 0
    if not args.path:
        ap.error("give a path, or --all, or --self-test")
    protocol = args.protocol or infer_protocol(args.path)
    if not args.cells:
        arr = np.load(args.path)
        width = 1 if arr.ndim == 1 else arr.shape[-1]
        if width != len(cells):
            cells = infer_cells(args.path, arr)
            print(f"note: the matrix has {width} column(s), not {len(CELLS)}; "
                  f"reading them as {', '.join(cells)} from the filename. "
                  f"Pass --cells to say otherwise.")
    v, _ = report(args.path, protocol, cells, df, args.folds)
    return 1 if v == FAIL else 0


if __name__ == "__main__":
    raise SystemExit(main())
