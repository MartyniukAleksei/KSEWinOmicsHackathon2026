"""Choose the configuration we submit by its score, not by assumption.

Both inference scripts used to ship one hard-coded configuration: the one that
happened to be best when the weights were written. This module turns that into
a measurement. Every candidate configuration we actually have is scored here,
with *this* repository's scorer (`src/scoring.py`) and *this* repository's folds
(`artifacts/folds.npz`), on **both** CV protocols, and the submitted one is the
winner of that table rather than a constant in a JSON file.

What a candidate is
-------------------
A candidate is a pair:

  * an out-of-fold matrix per protocol, so it can be *scored* honestly, and
  * an inference recipe whose weights are on disk, so it can be *run*.

A candidate missing the first cannot be ranked; a candidate missing the second
is ranked and printed but never selected, because selecting it would produce a
submission we cannot generate. Both facts are printed, so "we have no weights
for the branch that wins on paper" is visible rather than silent.

The selection rule (`--criterion`)
----------------------------------
`both` (default) follows the gate in `harness/ml/06-architecture-of-record.md`
§3: a challenger replaces the incumbent only if it is at least as good on
*both* protocols and strictly better on one. One protocol is not a result.
`sum`, `cluster` and `family` are there for inspection; `sum` in particular will
happily pick a candidate that buys cluster points by losing family ones, which
is exactly the mistake the `both` rule exists to prevent.

Ties and noise
--------------
Seed spread on the main task is +/-0.11 on cluster and +/-0.42 on family, so a
margin below `--min-margin` (default 0.05) is reported as a tie and leaves the
incumbent in place. Changing the submitted model for a tenth of a point of
measurement noise is not an improvement.

    .venv/bin/python src/select_best.py                 # main task table
    .venv/bin/python src/select_best.py --task bonus    # bonus (hepa) table
    .venv/bin/python src/select_best.py --json artifacts/selection_main.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import CELLS, KAPPA  # noqa: E402
from scoring import score  # noqa: E402

TRAIN_TSV = "Data/WinOmicsHack_YP_IRES_train.tsv"
ART_FINAL = "artifacts/final"
ART_BONUS = "artifacts/bonus"
N_ROWS = 1686
PROTOCOLS: tuple[str, ...] = ("cluster", "family")
MAIN_SEEDS: tuple[int, ...] = (42, 43, 44, 45, 46)

#: Below this margin two candidates are a tie and the incumbent keeps its place.
#: Seed spread is +/-0.11 (cluster) and +/-0.42 (family); 0.05 is inside both.
MIN_MARGIN = 0.05


# ------------------------------------------------------------------ inputs

def load_truth() -> pd.DataFrame:
    """The training table, which is the only labelled data we ever get."""
    if not os.path.exists(TRAIN_TSV):
        raise FileNotFoundError(
            f"{TRAIN_TSV} not found; selection needs labels to score against")
    return pd.read_csv(TRAIN_TSV, sep="\t")


def as_matrix(path: str, n_cols: int) -> np.ndarray:
    """Load an OOF file as (N_ROWS, n_cols), fixing a transposed save."""
    arr = np.load(path)
    if arr.ndim == 1:
        arr = arr[:, None]
    if arr.shape[0] != N_ROWS and arr.shape[1] == N_ROWS:
        arr = arr.T
    if arr.shape != (N_ROWS, n_cols):
        raise ValueError(f"{path}: expected ({N_ROWS}, {n_cols}), got {arr.shape}")
    return arr.astype(float)


def have(*paths: str) -> bool:
    return all(os.path.exists(p) for p in paths)


def _boosters_present(art_dir: str, names) -> bool:
    return have(*[os.path.join(art_dir, n) for n in names])


def main_weights_ready(art_dir: str = ART_FINAL) -> bool:
    """The 9-booster A+G composition plus its calibration constants."""
    names = ["calibration.json"] + [f"{c}_{s}.txt" for c in CELLS
                                    for s in ("reg_full", "clf", "reg_act")]
    return _boosters_present(art_dir, names)


def bonus_weights_ready(art_dir: str = ART_BONUS, cell: str = "hepa") -> bool:
    """The hepa specialist: bonus.json plus one booster trio per seed."""
    if not have(os.path.join(art_dir, "bonus.json")):
        return False
    try:
        with open(os.path.join(art_dir, "bonus.json")) as fh:
            meta = json.load(fh)
    except (OSError, ValueError):
        return False
    if cell not in meta.get("cells", []):
        return False
    names = [f"{cell}_{stage}_s{seed}.txt"
             for seed in meta.get("seeds", []) for stage in ("full", "clf", "act")]
    return bool(names) and _boosters_present(art_dir, names)


# ------------------------------------------------------- rank arithmetic

def normal_scores(v: np.ndarray) -> np.ndarray:
    """Ranks mapped onto a standard normal; ties averaged.

    The same transform `src/bonus.py` uses for its actives head. Blending in
    rank space is the repository's merge rule (architecture of record, §3):
    blocks 1, 2 and 4 are rank-based, so a rank blend cannot be flattered by one
    branch simply having a wider spread than another.
    """
    from scipy.stats import norm, rankdata
    r = rankdata(v, method="average")
    return norm.ppf(r / (len(v) + 1.0))


def match_distribution(values: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Reorder `reference`'s own values to follow `values`' ranking.

    A blend changes the *order* of a column and nothing else: the result holds
    exactly the multiset of numbers the incumbent column held, so its spread,
    its centre and therefore block 3's amplitude are untouched, while blocks 1,
    2 and 4 see the new order. Without this, mixing standardised scores would
    hand `calibrate` a column with sd 1 where it expects log2 units, and the
    amplitude -- the one thing `s = 0.20` was derived for -- would be wrong.
    """
    from scipy.stats import rankdata
    order = rankdata(values, method="ordinal").astype(int) - 1
    return np.sort(reference)[order]


def blend_column(base: np.ndarray, other: np.ndarray, weight: float) -> np.ndarray:
    """Rank-blend `other` into `base` with `weight`, on `base`'s own scale."""
    if not 0.0 <= weight <= 1.0:
        raise ValueError(f"weight must be in [0, 1], got {weight}")
    if weight == 0.0:
        return base.copy()
    mix = (1.0 - weight) * normal_scores(base) + weight * normal_scores(other)
    return match_distribution(mix, base)


# ----------------------------------------------------------- calibration

def calibrate_like_inference(y: dict, meta: dict, cells) -> dict:
    """`predict.calibrate`, duplicated here without importing LightGBM.

    Scoring a candidate the way the submission is *not* written would make
    block 3 a fiction, so every main-task candidate goes through the same
    shared-scale calibration the inference script applies.
    """
    out = {}
    for c in cells:
        v = np.asarray(y[c], dtype=float)
        thr = np.quantile(v, 1.0 - meta["pi"][c])
        m = v >= thr
        centre = float(v[m].mean()) if m.any() else float(v.mean())
        out[c] = meta["kappa"][c] + meta["s"] * (v - centre)
    return out


def load_calibration(art_dir: str = ART_FINAL) -> dict:
    path = os.path.join(art_dir, "calibration.json")
    with open(path) as fh:
        return json.load(fh)


# ---------------------------------------------------------------- scoring

def score_main(mat: np.ndarray, df: pd.DataFrame, meta: dict | None = None,
               cells: tuple[str, ...] = CELLS) -> dict:
    """Full 75-point score of a (1686, 3) log2 matrix, as a submission."""
    if meta is not None:
        y = calibrate_like_inference(
            {c: mat[:, i] for i, c in enumerate(cells)}, meta, cells)
        mat = np.column_stack([y[c] for c in cells])
    pred = pd.DataFrame({"guid": df.guid})
    for i, c in enumerate(cells):
        pred[f"rel_{c}"] = np.power(2.0, np.clip(mat[:, i], -30, 30))
    truth = pd.DataFrame({"guid": df.guid})
    for c in cells:
        truth[f"log2_{c}"] = df[f"log2_{c}"].to_numpy(float)
    s = score(pred, truth)
    return {"block1": s["block1"], "block2": s["block2"], "block3": s["block3"],
            "block4": s["block4"], "total": s["total"]}


def score_bonus(col: np.ndarray, df: pd.DataFrame, cell: str = "hepa") -> dict:
    """Blocks 1-3 for one cell type, 3 points each: the bonus's 9."""
    from bonus import bonus_score  # pulls LightGBM; only needed for the bonus
    s = bonus_score(np.asarray(col, dtype=float),
                    df[f"log2_{cell}"].to_numpy(float), cell, df)
    return {"block1": s["block1"], "block2": s["block2"], "block3": s["block3"],
            "block3_proj": s["block3_proj"], "total": s["total"],
            "total_proj": s["block1"] + s["block2"] + s["block3_proj"],
            "average_precision": s["average_precision"],
            "spearman_active": s["spearman_active"],
            "rmse_active": s["rmse_active"]}


# ------------------------------------------------------------- candidates

@dataclass
class Candidate:
    """One configuration: how to score it, and how to run it."""
    name: str
    recipe: dict                      # consumed by the inference script
    runnable: bool
    note: str = ""
    incumbent: bool = False
    scores: dict = field(default_factory=dict)   # protocol -> score dict
    seed_spread: dict = field(default_factory=dict)

    def total(self, protocol: str) -> float | None:
        """The number this candidate is ranked on.

        AGENTS.md rule 6: a result is a mean over seeds, not one seed. Where
        the per-seed matrices exist the mean is what ranks; where a branch was
        saved for one seed only, its single number has to stand, and the table
        prints the spread next to it so the two are not confused.
        """
        sp = self.seed_spread.get(protocol)
        if sp is not None:
            return float(sp["mean"])
        s = self.scores.get(protocol)
        return None if s is None else float(s["total"])

    def std(self, protocol: str) -> float | None:
        sp = self.seed_spread.get(protocol)
        return None if sp is None else float(sp["std"])

    def scored_on_all(self, protocols=PROTOCOLS) -> bool:
        return all(self.total(p) is not None for p in protocols)


def _oof_main(protocol: str, seed: int) -> str:
    return f"artifacts/oof_{protocol}_seed{seed}.npy"


def _mean_over_seeds(protocol: str, template, seeds, n_cols: int):
    """Mean of the per-seed OOF matrices that exist, and which seeds those were."""
    mats, used = [], []
    for s in seeds:
        p = template(protocol, s)
        if os.path.exists(p):
            mats.append(as_matrix(p, n_cols))
            used.append(s)
    if not mats:
        return None, []
    return np.mean(mats, axis=0), used


#: Main-task branches that have an OOF matrix on both protocols. `weights` says
#: whether their inference weights ship: a branch measured in a notebook and
#: never serialised is still worth printing, and must never be selected.
MAIN_BRANCHES: tuple[dict, ...] = (
    {"key": "m2", "label": "m2 (CNN, Colab)",
     "tmpl": lambda p, s: f"artifacts/oof_m2_{p}_seed{s}.npy",
     "seeds": MAIN_SEEDS, "weights": False,
     "note": "trained in Colab, no serialised weights in this repository"},
    {"key": "sar_lgb", "label": "SAR LightGBM",
     "tmpl": lambda p, s: f"artifacts/oof_sar_lgb_{p}.npy",
     "seeds": (42,), "weights": False, "note": "no serialised weights"},
    {"key": "sar_xgb", "label": "SAR XGBoost",
     "tmpl": lambda p, s: f"artifacts/oof_sar_xgb_{p}.npy",
     "seeds": (42,), "weights": False, "note": "no serialised weights"},
    {"key": "circ_bpp", "label": "circular ViennaRNA + BPP",
     "tmpl": lambda p, s: f"artifacts/oof_circ_bpp_{p}.npy",
     "seeds": (42,), "weights": False, "note": "no serialised weights"},
    {"key": "rnafm_v2", "label": "RNA-FM fine-tuned v2",
     "tmpl": lambda p, s: f"artifacts/oof_rnafm_v2_{p}.npy",
     "seeds": (42,), "weights": False,
     "note": "checkpoints absent from artifacts/rnafm/"},
    {"key": "s4_A", "label": "frozen RNA-FM + A",
     "tmpl": lambda p, s: f"artifacts/oof_s4_A_{p}.npy",
     "seeds": (42,), "weights": False, "note": "embedding branch, closed 19.12"},
    # Added 20.12 03:46 by the feature/multi-task lane. Five seeds, both
    # protocols, honest inner early stopping -- the same contract as m0, so
    # these rank on equal terms. None has serialised weights yet, which is the
    # single thing standing between them and the submission.
    {"key": "hepa_oof_feat", "label": "hepatocyte-coupled heads",
     "tmpl": lambda p, s: f"artifacts/oof_hepa_oof_feat_{p}_seed{s}.npy",
     "seeds": MAIN_SEEDS, "weights": False,
     "note": "src/branch_hepa_coupled.py --mode oof_feat; no weights on disk"},
    {"key": "pooled_mt", "label": "pooled multi-task LightGBM",
     "tmpl": lambda p, s: f"artifacts/oof_pooled_mt_{p}_seed{s}.npy",
     "seeds": MAIN_SEEDS, "weights": False,
     "note": "src/branch_hepa_coupled.py --mode pooled_mt; no weights on disk"},
    {"key": "pooled_mt_motifs", "label": "pooled multi-task + Tier-A motifs",
     "tmpl": lambda p, s: f"artifacts/oof_pooled_mt_motifs_{p}_seed{s}.npy",
     "seeds": MAIN_SEEDS, "weights": False,
     "note": "the lane's recommended stack component; no weights on disk"},
    {"key": "feat_motifs", "label": "base + Tier-A motifs (+16 cols)",
     "tmpl": lambda p, s: f"artifacts/oof_feat_motifs_{p}_seed{s}.npy",
     "seeds": MAIN_SEEDS, "weights": False,
     "note": "src/branch_newfeat.py; kept on measurement, no weights on disk"},
    {"key": "feat_junction", "label": "base + 3' bins & backsplice junction",
     "tmpl": lambda p, s: f"artifacts/oof_feat_junction_{p}_seed{s}.npy",
     "seeds": MAIN_SEEDS, "weights": False,
     "note": "best standalone family total measured; no weights on disk"},
    {"key": "feat_local", "label": "base + local 20-nt window grid",
     "tmpl": lambda p, s: f"artifacts/oof_feat_local_{p}_seed{s}.npy",
     "seeds": MAIN_SEEDS, "weights": False,
     "note": "dropped on measurement; listed so the drop stays visible"},
)

#: Blends of two branches, rank-averaged, as the merge rule prescribes. A blend
#: is runnable only if both its parts are, so the lane's recommended
#: `50/50 feat_motifs + pooled_mt_motifs` is scored and printed but cannot be
#: selected until someone serialises weights for it.
MAIN_BLENDS: tuple[dict, ...] = (
    {"label": "50/50 feat_motifs + pooled_mt_motifs",
     "parts": ("feat_motifs", "pooled_mt_motifs"),
     "note": "the feature lane's recommendation, 20.12 03:46; no weights on disk"},
    {"label": "50/50 m0 + pooled_mt_motifs",
     "parts": ("m0", "pooled_mt_motifs"),
     "note": "m0 ships, pooled_mt_motifs does not; no weights for the blend"},
)

#: Weight the hepa specialist gets in the main submission's hepa column. 0.0 is
#: the incumbent and is always in the table as the thing to beat.
HEPA_OVERLAY_WEIGHTS: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0)


def main_candidates(df: pd.DataFrame, meta: dict,
                    protocols=PROTOCOLS) -> list[Candidate]:
    """Every main-task configuration we can score, scored on both protocols."""
    n = len(CELLS)
    runnable_main = main_weights_ready()
    spec_ready = bonus_weights_ready()
    hepa_i = CELLS.index("hepa")
    cands: list[Candidate] = []

    # --- the incumbent and the hepa overlays on top of it -----------------
    base: dict[str, np.ndarray] = {}
    per_seed_mats: dict[str, list[np.ndarray]] = {}
    for p in protocols:
        mats, used = [], []
        for s in MAIN_SEEDS:
            path = _oof_main(p, s)
            if os.path.exists(path):
                mats.append(as_matrix(path, n))
                used.append(s)
        if not mats:
            continue
        per_seed_mats[p] = mats
        base[p] = as_matrix(_oof_main(p, 42), n) if os.path.exists(
            _oof_main(p, 42)) else np.mean(mats, axis=0)

    spec_oof = {p: f"artifacts/oof_bonus_honest_hepa_{p}_s42.npy"
                for p in protocols}
    spec_have = all(os.path.exists(v) for v in spec_oof.values())

    for w in HEPA_OVERLAY_WEIGHTS:
        if w > 0.0 and not spec_have:
            continue
        name = ("m0 (shipped A+G composition)" if w == 0.0
                else f"m0 + hepa specialist @ {w:g} on the hepa column")
        recipe = {"branch": "lightgbm", "artifacts": ART_FINAL}
        if w > 0.0:
            recipe["overlay"] = {"hepa": {"source": "bonus_specialist",
                                          "artifacts": ART_BONUS, "weight": w}}
        c = Candidate(
            name=name, recipe=recipe,
            runnable=runnable_main and (w == 0.0 or spec_ready),
            incumbent=(w == 0.0),
            note=("" if w == 0.0 else
                  "rank blend, hepa column only; mtubes and tcell untouched"))
        if not runnable_main:
            c.note = (c.note + "; " if c.note else "") + \
                "artifacts/final is incomplete"
        elif w > 0.0 and not spec_ready:
            c.note += "; specialist weights absent from artifacts/bonus"
        for p in protocols:
            if p not in base:
                continue
            mat = base[p].copy()
            if w > 0.0:
                mat[:, hepa_i] = blend_column(
                    mat[:, hepa_i], as_matrix(spec_oof[p], 1)[:, 0], w)
            c.scores[p] = score_main(mat, df, meta)
            # The same overlay applied to every seed's matrix, so the margin
            # against the incumbent is read against seed noise measured on the
            # identical configuration rather than on the incumbent's alone.
            if p in per_seed_mats:
                totals = []
                for m_s in per_seed_mats[p]:
                    m_s = m_s.copy()
                    if w > 0.0:
                        m_s[:, hepa_i] = blend_column(
                            m_s[:, hepa_i], as_matrix(spec_oof[p], 1)[:, 0], w)
                    totals.append(score_main(m_s, df, meta)["total"])
                c.seed_spread[p] = {"mean": float(np.mean(totals)),
                                    "std": float(np.std(totals)),
                                    "n_seeds": len(totals)}
        cands.append(c)

    # --- branches with an OOF matrix but no weights -----------------------
    per_branch: dict[str, dict[str, list[np.ndarray]]] = {
        "m0": {p: per_seed_mats[p] for p in per_seed_mats}}
    for b in MAIN_BRANCHES:
        c = Candidate(name=b["label"],
                      recipe={"branch": b["key"]},
                      runnable=bool(b["weights"]), note=b["note"])
        per_branch[b["key"]] = {}
        for p in protocols:
            mats = []
            for s in b["seeds"]:
                path = b["tmpl"](p, s)
                if os.path.exists(path):
                    m_s = as_matrix(path, n)
                    if not np.isfinite(m_s).all():   # rnafm/sar leave the 88
                        m_s = np.where(np.isfinite(m_s), m_s, np.nanmin(m_s))
                    mats.append(m_s)
            if not mats:
                continue
            per_branch[b["key"]][p] = mats
            c.scores[p] = score_main(np.mean(mats, axis=0), df, meta)
            if len(mats) > 1:
                totals = [score_main(m_s, df, meta)["total"] for m_s in mats]
                c.seed_spread[p] = {"mean": float(np.mean(totals)),
                                    "std": float(np.std(totals)),
                                    "n_seeds": len(totals)}
        if c.scores:
            cands.append(c)

    # --- rank-averaged blends of two branches -----------------------------
    for bl in MAIN_BLENDS:
        a_key, b_key = bl["parts"]
        if a_key not in per_branch or b_key not in per_branch:
            continue
        c = Candidate(name=bl["label"],
                      recipe={"blend": list(bl["parts"])},
                      runnable=False, note=bl["note"])
        for p in protocols:
            ma, mb = per_branch[a_key].get(p), per_branch[b_key].get(p)
            if not ma or not mb:
                continue
            totals = []
            for m_a, m_b in zip(ma, mb):
                mix = np.column_stack([
                    blend_column(m_a[:, j], m_b[:, j], 0.5)
                    for j in range(n)])
                totals.append(score_main(mix, df, meta)["total"])
            c.scores[p] = {"total": float(np.mean(totals))}
            c.seed_spread[p] = {"mean": float(np.mean(totals)),
                                "std": float(np.std(totals)),
                                "n_seeds": len(totals)}
        if c.scores:
            cands.append(c)
    return cands


#: Bonus candidates. The organisers' own fallback rule puts the main model's
#: `rel_hepa` column in this table: "if the specialist is not better, the
#: hepatocyte predictions from your main-task submission will be used instead"
#: (BonusTaskDescription.md). Anything that mixes the two is absent on purpose:
#: the bonus forbids mtubes and tcell labels in the model, and the main model is
#: trained on all three, so a blend is not an admissible bonus submission.
BONUS_VARIANTS: tuple[dict, ...] = (
    {"key": "specialist", "label": "hepa specialist (shipped weights)",
     "tmpl": "artifacts/oof_bonus_honest_hepa_{p}_s42.npy",
     "weights": True, "incumbent": True,
     "note": "leak-free out-of-fold matrix; early stopping on an inner split"},
    {"key": "specialist_leaky", "label": "hepa specialist, leaky early stopping",
     "tmpl": "artifacts/oof_bonus_hepa_{p}.npy", "weights": False,
     "note": "superseded: the held-out fold reached valid_sets, 20.12 02:00"},
    {"key": "bonus2_base_rank_b1b2b3", "label": "specialist, base + rank target",
     "tmpl": "artifacts/oof_bonus2_hepa_base_rank_b1b2b3_{p}.npy",
     "weights": False, "note": "3-seed sweep, same leak as the row above"},
    {"key": "bonus2_struct2_b1b2b3", "label": "specialist + 121 struct2 features",
     "tmpl": "artifacts/oof_bonus2_hepa_struct2_b1b2b3_{p}.npy",
     "weights": False, "note": "rejected on measurement, same leak"},
    {"key": "bonus2_all_b1b2b3", "label": "specialist + ext + struct2",
     "tmpl": "artifacts/oof_bonus2_hepa_all_b1b2b3_{p}.npy",
     "weights": False, "note": "rejected on measurement, same leak"},
)


def bonus_candidates(df: pd.DataFrame, meta: dict, cell: str = "hepa",
                     protocols=PROTOCOLS) -> list[Candidate]:
    """The specialist's variants, plus the main model's column for that cell."""
    cands: list[Candidate] = []
    spec_ready = bonus_weights_ready(cell=cell)

    for v in BONUS_VARIANTS:
        c = Candidate(name=v["label"],
                      recipe={"model": "bonus_specialist",
                              "artifacts": ART_BONUS, "cell": cell,
                              "variant": v["key"]},
                      runnable=bool(v["weights"]) and spec_ready,
                      incumbent=bool(v.get("incumbent")), note=v["note"])
        if v["weights"] and not spec_ready:
            c.note += "; weights absent from artifacts/bonus"
        for p in protocols:
            path = v["tmpl"].format(p=p)
            if os.path.exists(path):
                c.scores[p] = score_bonus(as_matrix(path, 1)[:, 0], df, cell)
        if c.scores:
            cands.append(c)

    # The main model's own column for this cell, calibrated the way its
    # submission calibrates it, so block 3 is the one it would really score.
    c = Candidate(name="main model, rel_%s column" % cell,
                  recipe={"model": "main", "artifacts": ART_FINAL, "cell": cell},
                  runnable=main_weights_ready(),
                  note="the organisers' fallback; trained on all three cells")
    i = CELLS.index(cell)
    for p in protocols:
        mat, used = _mean_over_seeds(p, _oof_main, MAIN_SEEDS, len(CELLS))
        path = _oof_main(p, 42)
        if not os.path.exists(path):
            continue
        raw = as_matrix(path, len(CELLS))
        cal = calibrate_like_inference(
            {cc: raw[:, j] for j, cc in enumerate(CELLS)}, meta, CELLS)
        c.scores[p] = score_bonus(cal[cell], df, cell)
    if c.scores:
        cands.append(c)

    # What the organisers' fallback would score *after* the main task's own
    # selection put the specialist into its hepa column. Informational and
    # never selectable: a column that mixes the specialist with a model trained
    # on mtubes and tcell labels is not an admissible bonus submission.
    if spec_ready and os.path.exists(f"artifacts/oof_bonus_honest_hepa_{protocols[0]}_s42.npy"):
        c2 = Candidate(
            name="main model's hepa column after main selection",
            recipe={"model": "main_with_overlay", "cell": cell},
            runnable=False,
            note="inadmissible as a bonus submission (blends a model trained "
                 "on mtubes and tcell labels); shown because this is what the "
                 "organisers' fallback would now score")
        sel_main, _, _ = select("main", "both", cell, protocols, quiet=True)
        w = sel_main.recipe.get("overlay", {}).get(cell, {}).get("weight", 0.0)
        for p in protocols:
            path, spec = _oof_main(p, 42), f"artifacts/oof_bonus_honest_{cell}_{p}_s42.npy"
            if not (os.path.exists(path) and os.path.exists(spec)):
                continue
            raw = as_matrix(path, len(CELLS))
            col = raw[:, i]
            if w > 0.0:
                col = blend_column(col, as_matrix(spec, 1)[:, 0], w)
            raw = raw.copy()
            raw[:, i] = col
            cal = calibrate_like_inference(
                {cc: raw[:, j] for j, cc in enumerate(CELLS)}, meta, CELLS)
            c2.scores[p] = score_bonus(cal[cell], df, cell)
        if c2.scores:
            cands.append(c2)
    return cands


# ----------------------------------------------------------------- ranking

def pick(cands: list[Candidate], criterion: str = "both",
         protocols=PROTOCOLS, min_margin: float = MIN_MARGIN
         ) -> tuple[Candidate, str]:
    """Return the selected candidate and the sentence that justifies it."""
    eligible = [c for c in cands if c.runnable and c.scored_on_all(protocols)]
    if not eligible:
        raise RuntimeError(
            "no candidate is both runnable and scored on every protocol; "
            "selection cannot proceed")
    incumbent = next((c for c in eligible if c.incumbent), eligible[0])

    if criterion in ("cluster", "family"):
        best = max(eligible, key=lambda c: c.total(criterion))
        margin = best.total(criterion) - incumbent.total(criterion)
        if best is incumbent or margin < min_margin:
            return incumbent, (f"kept the incumbent: no candidate beats it on "
                               f"{criterion} by more than {min_margin:g}")
        return best, (f"best on {criterion} by {margin:+.3f} "
                      f"(one protocol only -- inspection, not the gate)")

    if criterion == "sum":
        key = lambda c: sum(c.total(p) for p in protocols)  # noqa: E731
        best = max(eligible, key=key)
        margin = key(best) - key(incumbent)
        if best is incumbent or margin < min_margin:
            return incumbent, ("kept the incumbent: no candidate beats it on "
                               "the summed protocols")
        return best, f"best on cluster + family by {margin:+.3f}"

    # criterion == "both": dominance, which is the gate in the architecture of
    # record. Ties go to the incumbent, so noise never changes the submission.
    challengers = []
    for c in eligible:
        if c is incumbent:
            continue
        deltas = [c.total(p) - incumbent.total(p) for p in protocols]
        if all(d >= -min_margin for d in deltas) and any(d > min_margin for d in deltas):
            challengers.append((min(deltas), sum(deltas), c))
    if not challengers:
        return incumbent, (
            f"kept the incumbent: nothing is at least as good on both "
            f"protocols and better on one by more than {min_margin:g}")
    challengers.sort(key=lambda t: (t[0], t[1]), reverse=True)
    worst_delta, sum_delta, best = challengers[0]
    return best, (f"beats the incumbent on both protocols "
                  f"(worst-protocol margin {worst_delta:+.3f}, "
                  f"sum {sum_delta:+.3f})")


def report(cands: list[Candidate], task: str, selected: Candidate,
           why: str, protocols=PROTOCOLS) -> None:
    cap = 75.0 if task == "main" else 9.0
    width = 44
    print(f"\n{'=' * 92}")
    print(f"CANDIDATES - {task} task, out of {cap:g} points, "
          f"scored on {' and '.join(protocols)}-CV")
    print("=" * 92)
    head = (f"{'':2s}{'candidate':<{width}s}"
            + "".join(f"{p:>18s}" for p in protocols) + f"{'run?':>6s}")
    print(head)
    print("-" * len(head))
    order = sorted(cands, key=lambda c: (
        -(min((c.total(p) for p in protocols if c.total(p) is not None),
              default=-1e9)), c.name))
    for c in order:
        mark = "*" if c is selected else ("=" if c.incumbent else " ")
        cols = ""
        for p in protocols:
            t, sd = c.total(p), c.std(p)
            if t is None:
                cols += f"{'--':>18s}"
            elif sd is None:
                cols += f"{t:>11.3f}{'(1 seed)':>7s}"
            else:
                cols += f"{t:>11.3f}{'+/-%.2f' % sd:>7s}"
        print(f"{mark} {c.name:<{width}s}{cols}"
              f"{'yes' if c.runnable else 'NO':>6s}")
        if c.note:
            print(f"  {'':<{width}s}  {c.note}")
    print("-" * len(head))
    print(f"*  selected: {selected.name}")
    print("=  incumbent (the configuration the weights were written for)")
    print(f"   reason: {why}")
    print("   mean +/- std over 5 seeds where the per-seed matrices exist; "
          "'(1 seed)' where they do not.")
    print("   'run?' NO means the branch has an out-of-fold matrix but no "
          "weights on disk,\n   so it is ranked for information and can never "
          "be selected.")


def to_json(cands: list[Candidate], selected: Candidate, why: str, task: str,
            criterion: str, protocols=PROTOCOLS) -> dict:
    return {
        "task": task,
        "criterion": criterion,
        "protocols": list(protocols),
        "min_margin": MIN_MARGIN,
        "selected": {"name": selected.name, "recipe": selected.recipe,
                     "reason": why,
                     "scores": {p: selected.scores.get(p) for p in protocols}},
        "candidates": [
            {"name": c.name, "runnable": c.runnable, "incumbent": c.incumbent,
             "note": c.note, "recipe": c.recipe,
             "scores": {p: c.scores.get(p) for p in protocols},
             "seed_spread": c.seed_spread}
            for c in cands],
    }


def select(task: str = "main", criterion: str = "both", cell: str = "hepa",
           protocols=PROTOCOLS, quiet: bool = False
           ) -> tuple[Candidate, list[Candidate], str]:
    """Score every candidate, pick one, and say why. The one entry point."""
    df = load_truth()
    meta = load_calibration()
    cands = (main_candidates(df, meta, protocols) if task == "main"
             else bonus_candidates(df, meta, cell, protocols))
    selected, why = pick(cands, criterion, protocols)
    if not quiet:
        report(cands, task, selected, why, protocols)
    return selected, cands, why


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", default="main", choices=["main", "bonus"])
    ap.add_argument("--cell", default="hepa", help="bonus cell type")
    ap.add_argument("--criterion", default="both",
                    choices=["both", "sum", "cluster", "family"])
    ap.add_argument("--protocols", nargs="+", default=list(PROTOCOLS))
    ap.add_argument("--json", default=None, help="write the table here")
    a = ap.parse_args()
    protocols = tuple(a.protocols)
    selected, cands, why = select(a.task, a.criterion, a.cell, protocols)
    if a.json:
        os.makedirs(os.path.dirname(a.json) or ".", exist_ok=True)
        with open(a.json, "w") as fh:
            json.dump(to_json(cands, selected, why, a.task, a.criterion,
                              protocols), fh, indent=1)
        print(f"\nwrote {a.json}")


if __name__ == "__main__":
    main()
