"""Refit rank and delta OOF on seeds 43-46 for final ensemble verification."""

from __future__ import annotations

import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, "src")
from branch_rank import build_X, fit_delta, fit_rank  # noqa: E402
from config import CELLS  # noqa: E402


df = pd.read_csv("Data/WinOmicsHack_YP_IRES_train.tsv", sep="\t")
X = build_X(df)
out = "work/ensemble_verify"
os.makedirs(out, exist_ok=True)
measured = np.column_stack([
    np.isfinite(df[f"log2_{cell}"].to_numpy(float)) for cell in CELLS
])

for protocol in ("cluster", "family"):
    for seed in range(43, 47):
        start = time.time()
        for name, fit in (("rank", fit_rank), ("delta", fit_delta)):
            path = f"{out}/oof_{name}_{protocol}_seed{seed}.npy"
            if not os.path.exists(path):
                arr = fit(X, df, protocol, seed)
                assert arr.shape == (len(df), len(CELLS))
                assert np.isfinite(arr[measured]).all()
                np.save(path, arr)
            print(protocol, seed, name, round(time.time() - start, 1), flush=True)
