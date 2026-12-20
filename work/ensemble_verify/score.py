"""Score the fixed equal-weight ensemble on the shared OOF folds.

Run after fitting rank/delta seeds 43-46. Seed 42 uses the committed OOF files.
The LightGBM input here is the honest, inner-early-stopped branch A OOF; the
shipped LightGBM A+G branch has only a single-seed OOF and is reported separately.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "src")
from config import CELLS, SEEDS  # noqa: E402
from scoring import score  # noqa: E402


ROOT = Path("work/ensemble_verify")
df = pd.read_csv("Data/WinOmicsHack_YP_IRES_train.tsv", sep="\t")
truth = df[["guid"] + [f"log2_{cell}" for cell in CELLS]]


def zscore(arr: np.ndarray) -> np.ndarray:
    return (arr - np.nanmean(arr, axis=0)) / np.nanstd(arr, axis=0)


def score_oof(arr: np.ndarray) -> dict:
    pred = df[["guid"]].copy()
    for i, cell in enumerate(CELLS):
        pred[f"rel_{cell}"] = np.exp2(np.clip(np.nan_to_num(arr[:, i]), -30, 30))
    return score(pred, truth)


results = {}
for protocol in ("cluster", "family"):
    rows = []
    for seed in SEEDS:
        base = np.load(f"artifacts/oof_{protocol}_seed{seed}.npy")
        m0 = np.load(ROOT / f"oof_m0_{protocol}_seed{seed}.npy")
        if seed == 42:
            rank = np.load(f"artifacts/oof_rank_{protocol}.npy")
            delta = np.load(f"artifacts/oof_delta_{protocol}.npy")
        else:
            rank = np.load(ROOT / f"oof_rank_{protocol}_seed{seed}.npy")
            delta = np.load(ROOT / f"oof_delta_{protocol}_seed{seed}.npy")
        blend = (zscore(base) + zscore(rank) + zscore(delta)) / 3
        m0_blend = (zscore(m0) + zscore(rank) + zscore(delta)) / 3
        b, r = score_oof(base), score_oof(blend)
        m0_result, m0_blend_result = score_oof(m0), score_oof(m0_blend)
        rows.append({
            "seed": seed,
            "base": {key: b[key] for key in ("block1", "block2", "block3", "block4", "total")},
            "blend": {key: r[key] for key in ("block1", "block2", "block3", "block4", "total")},
            "m0": {key: m0_result[key] for key in ("block1", "block2", "block3", "block4", "total")},
            "m0_blend": {key: m0_blend_result[key] for key in ("block1", "block2", "block3", "block4", "total")},
            "delta_total": r["total"] - b["total"],
            "m0_delta_total": m0_blend_result["total"] - m0_result["total"],
            "active_rho": {cell: r["per_cell"][cell]["spearman_active"] for cell in CELLS},
        })
    results[protocol] = rows
    print(protocol)
    for row in rows:
        print(row["seed"], "base", round(row["base"]["total"], 2),
              "blend", round(row["blend"]["total"], 2),
              "gain", round(row["delta_total"], 2),
              "m0", round(row["m0"]["total"], 2),
              "m0_blend", round(row["m0_blend"]["total"], 2),
              "m0_gain", round(row["m0_delta_total"], 2))
    for kind in ("base", "blend", "m0", "m0_blend"):
        vals = np.array([row[kind]["total"] for row in rows])
        print(kind, "mean", round(vals.mean(), 2), "std", round(vals.std(), 2))
    gain = np.array([row["delta_total"] for row in rows])
    print("paired gain mean", round(gain.mean(), 2), "std", round(gain.std(), 2))
    gain = np.array([row["m0_delta_total"] for row in rows])
    print("m0 paired gain mean", round(gain.mean(), 2), "std", round(gain.std(), 2))

with (ROOT / "scores.json").open("w") as f:
    json.dump(results, f, indent=2)
