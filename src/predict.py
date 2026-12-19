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

Self-test on sequences that exist nowhere in the training set:

    .venv/bin/python src/predict.py --self-test
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import CELLS  # noqa: E402
from features import build_features  # noqa: E402

ART_DIR = "artifacts/final"
CLIP_LO, CLIP_HI = 1e-6, 1e3
VALID_BASES = set("ACGTUN")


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

def load_model(art_dir: str = ART_DIR):
    meta_path = os.path.join(art_dir, "calibration.json")
    if not os.path.exists(meta_path):
        raise FileNotFoundError(
            f"{meta_path} not found. Fit and serialise the model first:\n"
            f"  .venv/bin/python src/fit_final.py")
    with open(meta_path) as fh:
        meta = json.load(fh)
    boosters = {}
    for c in meta["cells"]:
        for stage in ("reg_full", "clf", "reg_act"):
            path = os.path.join(art_dir, f"{c}_{stage}.txt")
            if not os.path.exists(path):
                raise FileNotFoundError(f"missing booster {path}")
            boosters[(c, stage)] = lgb.Booster(model_file=path)
    return meta, boosters


def predict_log2(X: pd.DataFrame, meta: dict, boosters: dict) -> dict:
    """The composition from harness/ml/03-heorhii-scoring-and-experiments.md (separation theorem, shared-scale calibration, branch G)."""
    cells = meta["cells"]
    reg_full, logit_p, y_act = {}, {}, {}
    for c in cells:
        reg_full[c] = boosters[(c, "reg_full")].predict(X)
        p = np.clip(boosters[(c, "clf")].predict(X), 1e-6, 1 - 1e-6)
        logit_p[c] = np.log(p / (1 - p))
        y_act[c] = boosters[(c, "reg_act")].predict(X)

    lam = meta["lambda"]
    g = {c: y_act[c] + lam * logit_p[c] - meta["mean_g"][c] for c in cells}
    shared = sum(g[c] for c in cells) / len(cells)
    y = {c: reg_full[c] + meta["nu_shared"] * shared
            + meta["nu_cell"] * (g[c] - shared) for c in cells}

    # Shared-scale calibration: blocks 1, 2 and 4 are rank-invariant under it,
    # block 3 is the only one it moves. The centring quantile uses pi_c, the
    # known active fraction, applied to this file's own predictions.
    out = {}
    for c in cells:
        thr = np.quantile(y[c], 1 - meta["pi"][c])
        m = y[c] >= thr
        centre = float(y[c][m].mean()) if m.any() else float(y[c].mean())
        out[c] = meta["kappa"][c] + meta["s"] * (y[c] - centre)
    return out


def run(in_path: str, out_path: str, art_dir: str = ART_DIR) -> pd.DataFrame:
    src = read_input(in_path)
    meta, boosters = load_model(art_dir)

    tag = "infer_" + hashlib.sha256(
        "".join(src.sequence).encode()).hexdigest()[:12]
    print(f"Featurising {len(src)} sequences (cache tag {tag}) ...")
    X = build_features(src.sequence.tolist(), use_structure=True,
                       do_pf=True, cache_tag=tag)

    missing = [f for f in meta["features"] if f not in X.columns]
    if missing:
        raise ValueError(f"feature mismatch: {len(missing)} columns the model "
                         f"was trained on are absent, e.g. {missing[:5]}")
    X = X[meta["features"]]

    y = predict_log2(X, meta, boosters)
    out = src[["guid", "sequence"]].copy()
    for c in meta["cells"]:
        out[f"rel_{c}"] = np.clip(np.power(2.0, np.clip(y[c], -30, 30)),
                                  CLIP_LO, CLIP_HI)
    validate_output(out, src)
    out.to_csv(out_path, index=False)
    print(f"Wrote {out_path}: {len(out)} rows, {len(meta['cells'])} cell types")
    for c in meta["cells"]:
        v = out[f"rel_{c}"]
        print(f"  rel_{c:7s} min={v.min():.3e}  median={v.median():.3e}  "
              f"max={v.max():.3e}")
    return out


# --------------------------------------------------------------- self-test

def self_test(art_dir: str = ART_DIR) -> None:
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
        out = run(src, dst, art_dir)
        again = run(src, os.path.join(tmp, "out2.csv"), art_dir)
        same = out.equals(again)
    print(f"\nself-test: {len(out)} synthetic rows predicted, "
          f"repeat run identical: {same}")
    assert same, "two runs on the same input disagree"
    print("self-test PASSED")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("input", nargs="?", help="submission-formatted CSV")
    ap.add_argument("output", nargs="?", help="where to write predictions")
    ap.add_argument("--artifacts", default=ART_DIR)
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        self_test(a.artifacts)
        return
    if not a.input or not a.output:
        ap.error("give an input and an output path, or --self-test")
    run(a.input, a.output, a.artifacts)


if __name__ == "__main__":
    main()
