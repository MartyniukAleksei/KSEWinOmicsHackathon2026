"""Inference: a submission-formatted CSV in, the same CSV with predictions out.

    .venv/bin/python src/predict.py benchmark.csv submission_StayHard.csv

The input needs the columns `guid` and `sequence`; `rel_*` columns may be absent
or empty. Row order and guids are preserved exactly. Every value written is
finite and strictly positive, because the scorer takes log2 of all of them.

Nothing here is cached from training: features, including the ViennaRNA
structure block, are computed for whatever sequences arrive, which is the point
of shipping a model rather than a table of answers. A structure cache keyed by
the hash of the input sequences is written next to the artifacts, so a second
run on the same file is fast; a different file recomputes.

Branches
--------
The script is a composition of *branches*. A branch is anything that can turn a
list of sequences into one log2 prediction per cell type:

    branch.predict_log2(sequences, cells) -> {cell: np.ndarray}   # log2 scale

Branches are registered by kind (`lightgbm`, `rnafm`, ...) and selected by a
config, never hard-coded: see `harness/ml/05-branch-interface.md`. The blend of
their log2 outputs, the shared-scale calibration (`s = 0.29`, derived
analytically as rho * R_hi) and the log2 -> ratio conversion are shared and
identical for every branch, so adding a branch cannot change how the output is
scaled.

`s` is derived for the ENSEMBLE THAT SHIPS, not for any one branch: z-scoring
several branches and averaging them narrows the spread, so a value that was
right for `lightgbm` alone is too small for a three-branch blend. Change the
branch set and `s` has to be re-derived from a real run of this script — see
`harness/ml/05-branch-interface.md`.

With no config file present exactly one branch runs, `lightgbm`, and the output
is bit-for-bit what it was before branches existed.

Which configuration ships — FROZEN 20.12.2026
---------------------------------------------
The configuration is **fixed**: whatever `artifacts/branches.json` declares,
which is the ensemble `lgbm + rank + delta`. Run-time selection exists
(`src/select_best.py`, flag `--select`) but is OFF by default, deliberately:

  * `artifacts/final/calibration.json` carries `s = 0.29`, derived for this
    ensemble and for no other — see its own `s_note`. Selection can return a
    different branch set, and `s` would then be the wrong scale for it. Block 3
    is the only block that reads absolute values, so the pairing of weights and
    `s` has to hold.
  * Selection reads the labelled training table. Present on our machine, it may
    be absent on someone else's, so the same command would produce a different
    model in the two places. A submission has to be reproducible by whoever
    runs this repository.

So the configuration is the same here and on a jury's machine, and it is the
one the shipped calibration was derived for. `--select` prints the candidate
table and honours the winner; it is for inspection and for the next time the
branch set changes, not for producing the submission.

    .venv/bin/python src/predict.py benchmark.csv submission_StayHard.csv
    .venv/bin/python src/predict.py --select ...       # measured winner instead
    .venv/bin/python src/predict.py --select-only      # just the table
    .venv/bin/python src/predict.py --list-branches
    .venv/bin/python src/predict.py --self-test
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from typing import Callable

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import CELLS  # noqa: E402
from features import build_features  # noqa: E402

ART_DIR = "artifacts/final"
BRANCH_CONFIG = "artifacts/branches.json"
CLIP_LO, CLIP_HI = 1e-6, 1e3
VALID_BASES = set("ACGTUN")

#: Used when `artifacts/branches.json` is absent. One branch, weight 1, which
#: is the pre-branch behaviour exactly.
DEFAULT_SPECS: tuple[dict, ...] = (
    {"name": "lgbm", "kind": "lightgbm", "weight": 1.0, "required": True},
)


# ------------------------------------------------------------- validation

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
        dup = df.guid[df.guid.duplicated()].iloc[0]
        raise ValueError(f"duplicate guid in input: {dup}")
    bad = df[df.sequence.str.len() == 0]
    if len(bad):
        raise ValueError(f"{len(bad)} rows have an empty sequence, "
                         f"first guid {bad.guid.iloc[0]}")
    for guid, seq in zip(df.guid, df.sequence):
        off = set(seq) - VALID_BASES
        if off:
            raise ValueError(f"guid {guid} has characters outside ACGTUN: "
                             f"{sorted(off)}")
    return df.reset_index(drop=True)


def validate_output(out: pd.DataFrame, src: pd.DataFrame) -> None:
    """Fail loudly here rather than silently scoring zero later."""
    assert list(out.guid) == list(src.guid), "guid order changed"
    assert len(out) == len(src), f"row count changed: {len(out)} vs {len(src)}"
    for c in CELLS:
        v = out[f"rel_{c}"].to_numpy(dtype=float)
        assert np.isfinite(v).all(), f"rel_{c} has non-finite values"
        assert (v > 0).all(), f"rel_{c} has values <= 0"
    deltas = [np.log2(out[f"rel_{a}"].to_numpy(dtype=float))
              - np.log2(out[f"rel_{b}"].to_numpy(dtype=float))
              for i, a in enumerate(CELLS) for b in CELLS[i + 1:]]
    for d in deltas:
        assert np.std(d) > 0, ("predictions are identical across cell types; "
                               "block 4 would score zero")


# ---------------------------------------------------------------- model

def load_meta(art_dir: str = ART_DIR) -> dict:
    """calibration.json alone: the constants every branch shares."""
    meta_path = os.path.join(art_dir, "calibration.json")
    if not os.path.exists(meta_path):
        raise FileNotFoundError(
            f"{meta_path} not found. Fit and serialise the model first:\n"
            f"  .venv/bin/python src/fit_final.py")
    with open(meta_path) as fh:
        return json.load(fh)


def load_model(art_dir: str = ART_DIR):
    """Load the boosters, one list per (cell, stage).

    A seed ensemble ships as `{cell}_{stage}_s{seed}.txt` and is declared by
    `"seeds"` in calibration.json; a single-seed model ships as
    `{cell}_{stage}.txt` and declares none. Both are loaded here, so artifacts
    written before the ensemble existed keep working unchanged.
    """
    meta = load_meta(art_dir)
    seeds = list(meta.get("seeds") or [])
    boosters = {}
    for c in meta["cells"]:
        for stage in ("reg_full", "clf", "reg_act"):
            if seeds:
                paths = [os.path.join(art_dir, f"{c}_{stage}_s{s}.txt")
                         for s in seeds]
            else:
                paths = [os.path.join(art_dir, f"{c}_{stage}.txt")]
            for path in paths:
                if not os.path.exists(path):
                    raise FileNotFoundError(f"missing booster {path}")
            boosters[(c, stage)] = [lgb.Booster(model_file=p) for p in paths]
    return meta, boosters


def _mean_predict(models: list, X: pd.DataFrame) -> np.ndarray:
    """Mean raw prediction over the seed ensemble.

    Averaging the heads and then composing is *identical* to composing each
    seed and then averaging, because `compose_log2` is affine in all three head
    outputs. Doing it here keeps the ensemble to four lines and leaves the
    composition, the constants and the calibration untouched.
    """
    acc = models[0].predict(X)
    for m in models[1:]:
        acc = acc + m.predict(X)
    return acc / len(models)


def compose_log2(X: pd.DataFrame, meta: dict, boosters: dict) -> dict:
    """The composition from harness/ml/03-heorhii-scoring-and-experiments.md (separation theorem, branch G).

    Returns the uncalibrated log2 score per cell type; `calibrate` is applied
    once to the blend of every branch, not here.
    """
    cells = meta["cells"]
    reg_full, logit_p, y_act = {}, {}, {}
    for c in cells:
        reg_full[c] = _mean_predict(boosters[(c, "reg_full")], X)
        p = np.clip(_mean_predict(boosters[(c, "clf")], X), 1e-6, 1 - 1e-6)
        logit_p[c] = np.log(p / (1 - p))
        y_act[c] = _mean_predict(boosters[(c, "reg_act")], X)

    lam = meta["lambda"]
    g = {c: y_act[c] + lam * logit_p[c] - meta["mean_g"][c] for c in cells}
    shared = sum(g[c] for c in cells) / len(cells)
    return {c: reg_full[c] + meta["nu_shared"] * shared
               + meta["nu_cell"] * (g[c] - shared) for c in cells}


def calibrate(y: dict, meta: dict, cells) -> dict:
    """Shared-scale calibration, applied once to the blended log2 score.

    Blocks 1, 2 and 4 are rank-invariant under it; block 3 is the only one it
    moves. The centring quantile uses pi_c, the known active fraction, applied
    to this file's own predictions. `s` is shared across cell types on purpose:
    per-cell amplitudes break block 4 (see harness/team/03-parallel-work-plan.md).
    """
    out = {}
    for c in cells:
        thr = np.quantile(y[c], 1 - meta["pi"][c])
        m = y[c] >= thr
        centre = float(y[c][m].mean()) if m.any() else float(y[c].mean())
        out[c] = meta["kappa"][c] + meta["s"] * (y[c] - centre)
    return out


def predict_log2(X: pd.DataFrame, meta: dict, boosters: dict) -> dict:
    """Back-compatible helper: compose and calibrate the LightGBM branch."""
    return calibrate(compose_log2(X, meta, boosters), meta, meta["cells"])


# --------------------------------------------------------------- branches

BRANCH_REGISTRY: dict[str, Callable[..., object]] = {}


def register_branch(kind: str):
    """Register a factory `make(**spec) -> branch` under `kind`.

    A branch object needs three things and nothing else:
      * `name`             - a label for logs,
      * `available()`      - cheap, no heavy imports, no weights loaded,
      * `predict_log2(sequences, cells) -> {cell: np.ndarray}` in log2 scale.
    `why_unavailable()` is optional and only used for the log line.
    """
    def deco(fn):
        BRANCH_REGISTRY[kind] = fn
        return fn
    return deco


class LightGbmBranch:
    """The 9-booster A+G composition in `artifacts/final/`."""

    def __init__(self, name: str = "lgbm", art_dir: str = ART_DIR, **_ignored):
        self.name = name
        self.art_dir = art_dir
        self._loaded = None

    def available(self) -> bool:
        return os.path.exists(os.path.join(self.art_dir, "calibration.json"))

    def why_unavailable(self) -> str:
        return f"no calibration.json in {self.art_dir}/ (run src/fit_final.py)"

    def load(self):
        if self._loaded is None:
            self._loaded = load_model(self.art_dir)
        return self._loaded

    @property
    def meta(self) -> dict:
        return self.load()[0]

    def predict_log2(self, sequences, cells) -> dict:
        meta, boosters = self.load()
        tag = "infer_" + hashlib.sha256(
            "".join(sequences).encode()).hexdigest()[:12]
        print(f"Featurising {len(sequences)} sequences (cache tag {tag}) ...")
        X = build_features(list(sequences), use_structure=True, do_pf=True,
                           cache_tag=tag)
        missing = [f for f in meta["features"] if f not in X.columns]
        if missing:
            raise ValueError(f"feature mismatch: {len(missing)} columns the "
                             f"model was trained on are absent, e.g. "
                             f"{missing[:5]}")
        X = X[meta["features"]]
        y = compose_log2(X, meta, boosters)
        absent = [c for c in cells if c not in y]
        if absent:
            raise ValueError(f"the LightGBM artifacts have no head for "
                             f"{absent}; they cover {list(y)}")
        return {c: y[c] for c in cells}


@register_branch("lightgbm")
def _make_lightgbm(**spec):
    return LightGbmBranch(**spec)


@register_branch("rnafm")
def _make_rnafm(**spec):
    from branch_rnafm import make_branch  # torch stays out of this module
    return make_branch(**spec)


@register_branch("rank")
def _make_rank(**spec):
    from branch_rank import make_rank_branch
    return make_rank_branch(**spec)


@register_branch("delta")
def _make_delta(**spec):
    from branch_rank import make_delta_branch
    return make_delta_branch(**spec)


@register_branch("cnn")
def _make_cnn(**spec):
    from branch_cnn import make_branch  # torch stays out of this module
    return make_branch(**spec)


@register_branch("cnnpre")
def _make_cnnpre(**spec):
    from branch_cnnpre import make_branch  # torch stays out of this module
    return make_branch(**spec)


def load_specs(path: str | None = None) -> list[dict]:
    """Branch specs, from JSON if present, else the LightGBM-only default.

    The file is a list, or `{"branches": [...]}`; each entry is
    `{"name", "kind", "weight", "required", "zscore", ...}` and any extra key
    is handed to the branch factory (e.g. `ckpt_dir`, `device`).
    """
    path = path or BRANCH_CONFIG
    if os.path.exists(path):
        with open(path) as fh:
            cfg = json.load(fh)
        specs = cfg["branches"] if isinstance(cfg, dict) else cfg
        if not specs:
            raise ValueError(f"{path} lists no branches")
    else:
        specs = DEFAULT_SPECS
    out = []
    for i, s in enumerate(specs):
        s = dict(s)
        if "kind" not in s:
            raise ValueError(f"{path}: branch #{i} has no 'kind'")
        if s["kind"] not in BRANCH_REGISTRY:
            raise ValueError(f"{path}: unknown branch kind {s['kind']!r}; "
                             f"known kinds: {sorted(BRANCH_REGISTRY)}")
        s.setdefault("name", s["kind"])
        s.setdefault("weight", 1.0)
        s.setdefault("required", False)
        s.setdefault("zscore", False)
        if float(s["weight"]) < 0:
            raise ValueError(f"{path}: branch {s['name']} has a negative weight")
        out.append(s)
    return out


def build_branches(specs: list[dict]) -> list[tuple[dict, object]]:
    """Instantiate every spec. Construction must stay cheap: no weights yet."""
    built = []
    for s in specs:
        kwargs = {k: v for k, v in s.items()
                  if k not in ("kind", "weight", "required", "zscore")}
        built.append((s, BRANCH_REGISTRY[s["kind"]](**kwargs)))
    return built


def _zscore(v: np.ndarray) -> np.ndarray:
    sd = float(np.std(v))
    return (v - float(np.mean(v))) / sd if sd > 0 else v - float(np.mean(v))


def run_branches(sequences, specs: list[dict], cells) -> dict:
    """Run every available branch and blend their log2 outputs.

    A branch whose weights are not on disk is skipped with a warning unless its
    spec says `"required": true`, so a half-downloaded checkpoint degrades to
    the branches that are present instead of taking inference down. A single
    branch is passed through untouched: no arithmetic, hence no chance of a
    last-bit difference against the pre-branch pipeline.
    """
    active = []
    for spec, branch in build_branches(specs):
        if not branch.available():
            why = getattr(branch, "why_unavailable", lambda: "weights absent")()
            if spec["required"]:
                raise FileNotFoundError(
                    f"branch {spec['name']} is marked required but {why}")
            print(f"  branch {spec['name']:10s} SKIPPED ({why})")
            continue
        if float(spec["weight"]) == 0.0:
            print(f"  branch {spec['name']:10s} SKIPPED (weight 0)")
            continue
        active.append((spec, branch))
    if not active:
        raise RuntimeError("no branch is available; nothing to predict with")

    print("Branches: " + ", ".join(
        f"{s['name']}(w={float(s['weight']):g}"
        f"{', z' if s['zscore'] else ''})" for s, _ in active))

    outs = []
    for spec, branch in active:
        y = branch.predict_log2(list(sequences), cells)
        for c in cells:
            y[c] = np.asarray(y[c], dtype=float)
            if y[c].shape != (len(sequences),):
                raise ValueError(f"branch {spec['name']} returned "
                                 f"{y[c].shape} for {c}, expected "
                                 f"({len(sequences)},)")
            if not np.isfinite(y[c]).all():
                raise ValueError(f"branch {spec['name']} returned non-finite "
                                 f"log2 values for {c}")
            if spec["zscore"]:
                y[c] = _zscore(y[c])
        outs.append((float(spec["weight"]), y))

    if len(outs) == 1:
        return outs[0][1]
    total = sum(w for w, _ in outs)
    if total <= 0:
        raise ValueError("branch weights sum to zero")
    return {c: sum(w * y[c] for w, y in outs) / total for c in cells}


# ------------------------------------------------------------- selection

SELECTION_JSON = "artifacts/selection_main.json"


def resolve_configuration(art_dir: str, branch_config: str | None,
                          select: bool, criterion: str
                          ) -> tuple[list[dict], dict, str]:
    """Decide what to predict with: the measured winner, or the fixed config.

    Returns `(specs, overlay, origin)`. `overlay` maps a cell type to a
    secondary model whose *ranking* is mixed into that cell's column; it is
    empty unless selection chose one.
    """
    specs = load_specs(branch_config)
    for s in specs:
        if s["kind"] == "lightgbm":
            s.setdefault("art_dir", art_dir)
    if not select:
        return specs, {}, "fixed configuration (frozen; --select to choose by score)"
    cfg_path = branch_config or BRANCH_CONFIG
    if os.path.exists(cfg_path):
        print(f"\nNOTE: {cfg_path} exists, and selection replaces it. The "
              f"candidate table\n      covers the LightGBM branch and the "
              f"specialist overlay only, so a branch\n      configured there "
              f"will NOT run. Use --no-select to honour the file instead.")
    try:
        from select_best import select as run_selection, to_json, PROTOCOLS
        chosen, cands, why = run_selection("main", criterion)
    except Exception as exc:                      # labels or matrices absent
        print(f"\nWARNING: selection skipped ({type(exc).__name__}: {exc}).\n"
              f"         Falling back to the fixed configuration; the "
              f"submission is still valid,\n         but nothing verified that "
              f"it is the best configuration we have.")
        return specs, {}, "fixed configuration (selection unavailable)"
    try:
        os.makedirs(os.path.dirname(SELECTION_JSON) or ".", exist_ok=True)
        with open(SELECTION_JSON, "w") as fh:
            json.dump(to_json(cands, chosen, why, "main", criterion,
                              PROTOCOLS), fh, indent=1)
        print(f"\nselection table written to {SELECTION_JSON}")
    except OSError as exc:
        print(f"note: could not write {SELECTION_JSON}: {exc}")
    recipe = chosen.recipe
    specs = [{"name": "lgbm", "kind": "lightgbm", "weight": 1.0,
              "required": True, "zscore": False,
              "art_dir": recipe.get("artifacts", art_dir)}]
    return specs, dict(recipe.get("overlay", {})), f"selected: {chosen.name}"


def apply_overlay(y: dict, sequences, overlay: dict) -> dict:
    """Mix a secondary model's ranking into one cell type's column.

    Only the named column changes, and it keeps its own multiset of values, so
    the shared calibration downstream sees the amplitude it was derived for.
    The blend is done in rank space because blocks 1, 2 and 4 are rank-based.
    """
    if not overlay:
        return y
    from select_best import blend_column
    out = dict(y)
    for cell, spec in overlay.items():
        if cell not in out:
            raise ValueError(f"overlay names cell {cell!r}, which this model "
                             f"does not predict ({sorted(out)})")
        source = spec.get("source")
        if source != "bonus_specialist":
            raise ValueError(f"unknown overlay source {source!r}")
        weight = float(spec.get("weight", 0.0))
        if weight <= 0.0:
            continue
        import bonus
        meta_b, boosters_b = bonus.load_bonus(spec.get("artifacts",
                                                       "artifacts/bonus"))
        tag = "infer_" + hashlib.sha256(
            "".join(sequences).encode()).hexdigest()[:12]
        Xb = build_features(list(sequences), use_structure=True, do_pf=True,
                            cache_tag=tag)
        missing = [f for f in meta_b["features"] if f not in Xb.columns]
        if missing:
            raise ValueError(f"the {cell} specialist was trained on "
                             f"{len(missing)} features this run cannot build, "
                             f"e.g. {missing[:5]}")
        spec_log2 = bonus.predict_log2(Xb[meta_b["features"]], cell,
                                       meta_b, boosters_b)
        print(f"  overlay   {cell}: rank blend with the {cell} specialist, "
              f"weight {weight:g} (the column keeps its own scale)")
        out[cell] = blend_column(np.asarray(out[cell], dtype=float),
                                 np.asarray(spec_log2, dtype=float), weight)
    return out


def run(in_path: str, out_path: str, art_dir: str = ART_DIR,
        branch_config: str | None = None, select: bool = False,
        criterion: str = "both") -> pd.DataFrame:
    src = read_input(in_path)

    specs, overlay, origin = resolve_configuration(
        art_dir, branch_config, select, criterion)
    print(f"\nConfiguration: {origin}")

    # Calibration constants are shared by every branch and live with the
    # LightGBM artifacts, which always ship.
    meta = load_meta(art_dir)
    cells = list(meta["cells"])
    if set(cells) != set(CELLS):
        raise ValueError(f"artifacts cover {cells} but config.CELLS is "
                         f"{list(CELLS)}; refit before predicting")

    y = run_branches(src.sequence.tolist(), specs, cells)
    y = apply_overlay(y, src.sequence.tolist(), overlay)
    y = calibrate(y, meta, cells)

    out = src[["guid", "sequence"]].copy()
    for c in cells:
        out[f"rel_{c}"] = np.clip(np.power(2.0, np.clip(y[c], -30, 30)),
                                  CLIP_LO, CLIP_HI)
    validate_output(out, src)
    out.to_csv(out_path, index=False)
    print(f"Wrote {out_path}: {len(out)} rows, {len(cells)} cell types")
    for c in cells:
        v = out[f"rel_{c}"]
        print(f"  rel_{c:7s} min={v.min():.3e}  median={v.median():.3e}  "
              f"max={v.max():.3e}")
    return out


# --------------------------------------------------------------- self-test

def list_branches(art_dir: str = ART_DIR,
                  branch_config: str | None = None) -> None:
    specs = load_specs(branch_config)
    for s in specs:
        if s["kind"] == "lightgbm":
            s.setdefault("art_dir", art_dir)
    src = branch_config or BRANCH_CONFIG
    print(f"branch config: {src}"
          f"{'' if os.path.exists(src) else ' (absent, using the default)'}")
    for spec, branch in build_branches(specs):
        ok = branch.available()
        why = "" if ok else "  <- " + getattr(
            branch, "why_unavailable", lambda: "weights absent")()
        print(f"  {spec['name']:10s} kind={spec['kind']:9s} "
              f"w={float(spec['weight']):<5g} "
              f"required={str(spec['required']):5s} "
              f"{'READY' if ok else 'MISSING'}{why}")


def self_test(art_dir: str = ART_DIR, branch_config: str | None = None,
              select: bool = False, criterion: str = "both") -> None:
    """End-to-end run on sequences that are not in the training set."""
    rng = np.random.default_rng(0)
    rows = []
    for i in range(12):
        n = int(rng.integers(300, 1001))
        seq = "".join(rng.choice(list("ACGT"), size=n))
        rows.append({"guid": f"synthetic-{i:03d}", "sequence": seq})
    with tempfile.TemporaryDirectory() as tmp:
        src = os.path.join(tmp, "in.csv")
        dst = os.path.join(tmp, "out.csv")
        pd.DataFrame(rows).to_csv(src, index=False)
        out = run(src, dst, art_dir, branch_config, select, criterion)
        again = run(src, os.path.join(tmp, "out2.csv"), art_dir, branch_config,
                    select, criterion)
        same = out.equals(again)
        with open(dst, "rb") as fh:
            b1 = fh.read()
        with open(os.path.join(tmp, "out2.csv"), "rb") as fh:
            b2 = fh.read()
        byte_same = b1 == b2
    print(f"\nself-test: {len(out)} synthetic rows predicted, "
          f"repeat run identical: {same}")
    print(f"self-test: output files byte-identical: {byte_same}")
    assert same, "two runs on the same input disagree"
    assert byte_same, "two runs wrote different bytes"
    print("self-test PASSED")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("input", nargs="?", help="submission-formatted CSV")
    ap.add_argument("output", nargs="?", help="where to write predictions")
    ap.add_argument("--artifacts", default=ART_DIR)
    ap.add_argument("--branches", default=None,
                    help=f"branch config JSON (default {BRANCH_CONFIG})")
    ap.add_argument("--list-branches", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--select", dest="select", action="store_true",
                    help="choose the configuration by out-of-fold score "
                         "instead of the frozen artifacts/branches.json; see "
                         "the module docstring for why this is not the default")
    ap.add_argument("--no-select", dest="select", action="store_false",
                    help="the default; kept so older commands keep working")
    ap.set_defaults(select=False)
    ap.add_argument("--criterion", default="both",
                    choices=["both", "sum", "cluster", "family"],
                    help="'both' (default) requires a win on both CV "
                         "protocols; the rest are for inspection")
    ap.add_argument("--select-only", action="store_true",
                    help="print the candidate table and exit without predicting")
    a = ap.parse_args()
    if a.list_branches:
        list_branches(a.artifacts, a.branches)
        return
    if a.select_only:
        from select_best import select as run_selection
        run_selection("main", a.criterion)
        return
    if a.self_test:
        self_test(a.artifacts, a.branches, a.select, a.criterion)
        return
    if not a.input or not a.output:
        ap.error("give an input and an output path, or --self-test")
    run(a.input, a.output, a.artifacts, a.branches, a.select, a.criterion)


if __name__ == "__main__":
    main()
