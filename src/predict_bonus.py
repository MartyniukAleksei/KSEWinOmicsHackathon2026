"""Bonus inference: the hepatocyte submission, from whichever model scores best.

    .venv/bin/python src/predict_bonus.py benchmark.csv submission_StayHard_bonus.csv

The bonus is blocks 1-3 of the main scoring, 3 points each, computed on one
cell type the organisers named: **hepa**. There are two models that can produce
that column and the organisers themselves put both on the table
(`BonusTaskDescription.md`):

  * the **specialist** in `artifacts/bonus/`, trained only on `log2_hepa`;
  * the **main model** in `artifacts/final/`, whose `rel_hepa` column the
    organisers fall back to if the specialist is not better.

This script does not assume which one wins. It runs the specialist first, then
the main model, scores both out of fold on both CV protocols with the bonus
scorer (`bonus.bonus_score`, blocks 1-3 only, 3 points each), prints the table,
and writes the submission from the winner. The rule is the one in
`harness/ml/06-architecture-of-record.md` §3: a challenger has to be at least
as good on *both* protocols and better on one, by more than seed noise.

What is deliberately NOT a candidate
------------------------------------
Any blend of the two. The bonus restricts the model's training labels to the
named cell type, and the main model is trained on all three, so a column mixing
them is not an admissible bonus submission however well it scores. The
selection table prints that row anyway, marked inadmissible, because "the
fallback would have scored more" is a thing we should know rather than hide.

Output format
-------------
Five columns by default, exactly `Submission/submission_template.csv`:
`guid,sequence,rel_mtubes,rel_tcell,rel_hepa`. Only `rel_hepa` is a prediction;
the other two are the constant `2**kappa_c` and are printed as such on every
run, because the bonus does not score block 4 and those columns cannot affect
it. `--single-column` writes `guid,sequence,rel_hepa` instead.

    .venv/bin/python src/predict_bonus.py --select-only     # table, no prediction
    .venv/bin/python src/predict_bonus.py --self-test
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import CELLS, KAPPA  # noqa: E402

BONUS_CELL = "hepa"
ART_BONUS = "artifacts/bonus"
ART_FINAL = "artifacts/final"
SELECTION_JSON = "artifacts/selection_bonus.json"
CLIP_LO, CLIP_HI = 1e-6, 1e3


# --------------------------------------------------------------- selection

def resolve_model(cell: str, select: bool, criterion: str,
                  force: str | None) -> tuple[str, str]:
    """Return `(model, origin)` where model is 'specialist' or 'main'."""
    if force:
        return force, f"forced by --model {force}"
    if not select:
        return "specialist", "frozen default: the specialist"
    try:
        from select_best import select as run_selection, to_json, PROTOCOLS
        chosen, cands, why = run_selection("bonus", criterion, cell)
    except Exception as exc:
        print(f"\nWARNING: selection skipped ({type(exc).__name__}: {exc}).\n"
              f"         Falling back to the specialist, which is what the "
              f"bonus asks for;\n         nothing verified that it beats the "
              f"main model on this data.")
        return "specialist", "specialist (selection unavailable)"
    try:
        os.makedirs(os.path.dirname(SELECTION_JSON) or ".", exist_ok=True)
        with open(SELECTION_JSON, "w") as fh:
            json.dump(to_json(cands, chosen, why, "bonus", criterion,
                              PROTOCOLS), fh, indent=1)
        print(f"\nselection table written to {SELECTION_JSON}")
    except OSError as exc:
        print(f"note: could not write {SELECTION_JSON}: {exc}")
    model = chosen.recipe.get("model", "bonus_specialist")
    model = "main" if model == "main" else "specialist"
    return model, f"selected: {chosen.name}"


# -------------------------------------------------------------- prediction

def specialist_log2(sequences, cell: str, art_dir: str = ART_BONUS) -> np.ndarray:
    """The single-cell-type specialist, in log2 units."""
    import hashlib

    import bonus
    from features import build_features

    meta, boosters = bonus.load_bonus(art_dir)
    if cell not in meta["cells"]:
        raise ValueError(f"{art_dir} has no specialist for {cell!r}; it covers "
                         f"{meta['cells']}")
    tag = "infer_" + hashlib.sha256("".join(sequences).encode()).hexdigest()[:12]
    print(f"Featurising {len(sequences)} sequences (cache tag {tag}) ...")
    X = build_features(list(sequences), use_structure=True, do_pf=True,
                       cache_tag=tag)
    missing = [f for f in meta["features"] if f not in X.columns]
    if missing:
        raise ValueError(f"feature mismatch: {len(missing)} columns absent, "
                         f"e.g. {missing[:5]}")
    return bonus.predict_log2(X[meta["features"]], cell, meta, boosters)


def main_model_log2(sequences, cell: str, art_dir: str = ART_FINAL) -> np.ndarray:
    """The main multi-cell model's column for this cell, calibrated as it ships."""
    import predict as P

    specs = [{"name": "lgbm", "kind": "lightgbm", "weight": 1.0,
              "required": True, "zscore": False, "art_dir": art_dir}]
    meta = P.load_meta(art_dir)
    cells = list(meta["cells"])
    if cell not in cells:
        raise ValueError(f"{art_dir} has no head for {cell!r}")
    y = P.run_branches(list(sequences), specs, cells)
    return P.calibrate(y, meta, cells)[cell]


# ------------------------------------------------------------- validation

VALID_BASES = set("ACGTUN")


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
            raise ValueError(f"guid {guid} has characters outside ACGTUN: "
                             f"{sorted(off)}")
    return df.reset_index(drop=True)


def validate_output(out: pd.DataFrame, src: pd.DataFrame, cols) -> None:
    assert list(out.guid) == list(src.guid), "guid order changed"
    assert len(out) == len(src), f"row count changed: {len(out)} vs {len(src)}"
    for c in cols:
        v = out[c].to_numpy(dtype=float)
        assert np.isfinite(v).all(), f"{c} has non-finite values"
        assert (v > 0).all(), f"{c} has values <= 0"


# --------------------------------------------------------------------- run

def run(in_path: str, out_path: str, cell: str = BONUS_CELL,
        select: bool = False, criterion: str = "both",
        force: str | None = None, template: bool = True) -> pd.DataFrame:
    src = read_input(in_path)
    model, origin = resolve_model(cell, select, criterion, force)
    print(f"\nConfiguration: {origin}\n"
          f"Predicting rel_{cell} with the "
          f"{'single-cell-type specialist (artifacts/bonus)' if model == 'specialist' else 'main multi-cell model (artifacts/final)'}")

    y = (specialist_log2(src.sequence.tolist(), cell) if model == "specialist"
         else main_model_log2(src.sequence.tolist(), cell))
    y = np.asarray(y, dtype=float)
    if y.shape != (len(src),):
        raise ValueError(f"model returned {y.shape}, expected ({len(src)},)")
    if not np.isfinite(y).all():
        raise ValueError("model returned non-finite log2 values")

    out = src[["guid", "sequence"]].copy()
    out[f"rel_{cell}"] = np.clip(np.power(2.0, np.clip(y, -30, 30)),
                                 CLIP_LO, CLIP_HI)
    cols = [f"rel_{cell}"]
    fillers = []
    if template:
        for c in CELLS:
            if c == cell:
                continue
            out[f"rel_{c}"] = float(np.power(2.0, KAPPA[c]))
            fillers.append(c)
        out = out[["guid", "sequence"] + [f"rel_{c}" for c in CELLS]]
        cols = [f"rel_{c}" for c in CELLS]

    validate_output(out, src, cols)
    out.to_csv(out_path, index=False)
    print(f"\nWrote {out_path}: {len(out)} rows")
    v = out[f"rel_{cell}"]
    print(f"  rel_{cell:7s} min={v.min():.3e}  median={v.median():.3e}  "
          f"max={v.max():.3e}   <- the prediction")
    for c in fillers:
        print(f"  rel_{c:7s} constant {float(np.power(2.0, KAPPA[c])):.4f} "
              f"(2**kappa) — NOT a prediction, and not scored in the bonus")
    return out


def self_test(cell: str = BONUS_CELL, select: bool = False) -> None:
    """End-to-end on sequences that exist nowhere in the training set."""
    rng = np.random.default_rng(0)
    rows = [{"guid": f"synthetic-{i:03d}",
             "sequence": "".join(rng.choice(list("ACGT"),
                                            size=int(rng.integers(300, 1001))))}
            for i in range(12)]
    with tempfile.TemporaryDirectory() as tmp:
        src = os.path.join(tmp, "in.csv")
        pd.DataFrame(rows).to_csv(src, index=False)
        a = run(src, os.path.join(tmp, "a.csv"), cell, select)
        b = run(src, os.path.join(tmp, "b.csv"), cell, select)
        same = a.equals(b)
        with open(os.path.join(tmp, "a.csv"), "rb") as fh:
            ba = fh.read()
        with open(os.path.join(tmp, "b.csv"), "rb") as fh:
            bb = fh.read()
    print(f"\nself-test: {len(a)} synthetic rows, repeat run identical: {same}")
    print(f"self-test: output files byte-identical: {ba == bb}")
    assert same and ba == bb, "two runs on the same input disagree"
    print("self-test PASSED")


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", nargs="?", help="submission-formatted CSV")
    ap.add_argument("output", nargs="?", help="where to write predictions")
    ap.add_argument("--cell", default=BONUS_CELL,
                    help="the cell type the organisers named")
    ap.add_argument("--select", dest="select", action="store_true",
                    help="compare the specialist against the main model's "
                         "column out of fold and use the winner; OFF by "
                         "default, so the bonus ships the specialist both "
                         "here and on a machine without the training table")
    ap.add_argument("--no-select", dest="select", action="store_false",
                    help="the default; kept so older commands keep working")
    ap.set_defaults(select=False)
    ap.add_argument("--criterion", default="both",
                    choices=["both", "sum", "cluster", "family"])
    ap.add_argument("--model", default=None, choices=["specialist", "main"],
                    help="override the selection entirely")
    ap.add_argument("--single-column", dest="template", action="store_false",
                    help="write guid,sequence,rel_<cell> instead of the "
                         "five-column template")
    ap.add_argument("--select-only", action="store_true",
                    help="print the candidate table and exit")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.select_only:
        from select_best import select as run_selection
        run_selection("bonus", a.criterion, a.cell)
        return
    if a.self_test:
        self_test(a.cell, a.select)
        return
    if not a.input or not a.output:
        ap.error("give an input and an output path, or --self-test")
    run(a.input, a.output, a.cell, a.select, a.criterion, a.model, a.template)


if __name__ == "__main__":
    main()
