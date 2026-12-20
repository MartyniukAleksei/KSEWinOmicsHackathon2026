"""Honest five-seed OOF for the shipped LightGBM A+G composition.

Uses fixed training rounds, so the outer fold never selects its own iteration.
The fixed counts are declared here and are shared across seeds and protocols.
This checks the composition, not the exact all-data boosters shipped in final/.
"""

from __future__ import annotations

import os
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, "src")
from config import CELLS, KAPPA, SEEDS  # noqa: E402
from cv import load_folds  # noqa: E402
from features import build_features  # noqa: E402
from fit_final import CLF_PARAMS, REG_ACT_PARAMS, REG_FULL_PARAMS  # noqa: E402


ROUNDS = {"reg_full": 500, "clf": 180, "reg_act": 320}
OUT = "work/ensemble_verify"
os.makedirs(OUT, exist_ok=True)
df = pd.read_csv("Data/WinOmicsHack_YP_IRES_train.tsv", sep="\t")
X = build_features(df.sequence.tolist(), use_structure=True, do_pf=True, cache_tag="train")
print("features", X.shape, flush=True)

for protocol in ("cluster", "family"):
    folds = load_folds("artifacts/folds.npz", protocol, df.guid.to_numpy())
    for seed in SEEDS:
        path = f"{OUT}/oof_m0_{protocol}_seed{seed}.npy"
        if os.path.exists(path):
            print("cached", path, flush=True)
            continue
        start = time.time()
        parts = {stage: np.full((len(df), len(CELLS)), np.nan)
                 for stage in ("reg_full", "clf", "reg_act")}
        for ci, cell in enumerate(CELLS):
            y = df[f"log2_{cell}"].to_numpy(float)
            observed = np.isfinite(y)
            active = observed & (y > 0)
            for fold, (tr, va) in enumerate(folds):
                train = tr[observed[tr]]
                train_active = tr[active[tr]]
                jobs = (
                    ("reg_full", REG_FULL_PARAMS, y, train),
                    ("clf", CLF_PARAMS, active.astype(int), train),
                    ("reg_act", REG_ACT_PARAMS, y, train_active),
                )
                for stage, raw_params, target, idx in jobs:
                    if stage == "reg_act" and len(idx) < 30:
                        parts[stage][va, ci] = KAPPA[cell]
                        continue
                    params = dict(raw_params, seed=seed + fold,
                                  bagging_seed=seed + fold,
                                  feature_fraction_seed=seed + fold)
                    model = lgb.train(params, lgb.Dataset(X.iloc[idx], label=target[idx]),
                                      num_boost_round=ROUNDS[stage])
                    val = model.predict(X.iloc[va])
                    if stage == "clf":
                        p = np.clip(val, 1e-6, 1 - 1e-6)
                        val = np.log(p / (1 - p))
                    parts[stage][va, ci] = val
            print(protocol, seed, cell, "elapsed", round(time.time()-start, 1), flush=True)

        g = parts["reg_act"] + 0.1 * parts["clf"]
        g -= np.nanmean(g, axis=0)
        shared = g.mean(axis=1, keepdims=True)
        output = parts["reg_full"] + 1.5 * shared + 0.6 * (g - shared)
        assert output.shape == (len(df), len(CELLS)) and np.isfinite(output).all()
        np.save(path, output)
        print("wrote", path, "elapsed", round(time.time()-start, 1), flush=True)
