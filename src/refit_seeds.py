"""Refit the nine final boosters under several seeds, for the seed ensemble.

    .venv/bin/python src/refit_seeds.py                 # seeds 42..46
    .venv/bin/python src/refit_seeds.py --seeds 42 43 44
    .venv/bin/python src/refit_seeds.py --dry-run       # print the plan only

Why this exists
---------------
`artifacts/final/` ships one seed. Averaging the predictions of several seeds
is worth +0.89 under the cluster protocol and +0.47 under the family protocol,
measured on branch-A out-of-fold matrices in
`harness/ml/08-bohdan-seed-ensemble-and-m2-blend.md`. Unlike every other lever
in this repository it is pure variance reduction, so it cannot be
optimistically biased — but the measurement was made on branch A, while the
shipped model is the A+G composition, so treat the gain as an estimate for this
model rather than a measurement of it.

What it does NOT do
-------------------
No cross-validation, no constant tuning, no feature change. The round counts
are read verbatim from `model_files` in the existing `calibration.json`, so the
seed-42 member comes out bit-identical to the booster already on disk (the
script checks this and says so). Everything that decides the score other than
the seed is left exactly as it was.

Output: `{cell}_{stage}_s{seed}.txt` next to the current single-seed files,
which are left in place. `calibration.json` gains one key, `"seeds"`, which is
what makes `predict.py` load the ensemble; the previous file is kept as
`calibration.single-seed.json`. To revert, delete the `"seeds"` key — the
single-seed boosters never went anywhere.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import CELLS, SEEDS  # noqa: E402
from features import build_features  # noqa: E402
from fit_final import (  # noqa: E402
    CLF_PARAMS, OUT_DIR, REG_ACT_PARAMS, REG_FULL_PARAMS, TRAIN_TSV,
)

META = f"{OUT_DIR}/calibration.json"
BACKUP = f"{OUT_DIR}/calibration.single-seed.json"
STAGES = ("reg_full", "clf", "reg_act")
PARAMS = {"reg_full": REG_FULL_PARAMS, "clf": CLF_PARAMS,
          "reg_act": REG_ACT_PARAMS}


def shipped_rounds(meta: dict) -> dict:
    """Round counts of the boosters already on disk, verbatim."""
    out = {}
    for c in meta["cells"]:
        for stage in STAGES:
            key = f"{c}_{stage}"
            if key not in meta.get("model_files", {}):
                raise KeyError(f"{META} has no model_files['{key}']; refusing "
                               f"to guess the round count")
            out[(c, stage)] = int(meta["model_files"][key]["rounds"])
    return out


def rows_for(df: pd.DataFrame, cell: str, stage: str):
    y = df[f"log2_{cell}"].to_numpy(dtype=float)
    measured = np.isfinite(y)
    idx = np.where(measured)[0]
    if stage == "reg_full":
        return idx, y
    if stage == "clf":
        return idx, (y > 0).astype(float)
    label = (y > 0).astype(int)
    return idx[label[idx] == 1], y  # reg_act: true actives only


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    ap.add_argument("--artifacts", default=OUT_DIR)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    meta_path = os.path.join(a.artifacts, "calibration.json")
    with open(meta_path) as fh:
        meta = json.load(fh)
    if set(meta["cells"]) != set(CELLS):
        raise ValueError(f"{meta_path} covers {meta['cells']}, config.CELLS is "
                         f"{list(CELLS)}")
    rounds = shipped_rounds(meta)

    print(f"Seeds: {a.seeds}   boosters to fit: "
          f"{len(a.seeds) * len(CELLS) * len(STAGES)}")
    for (c, stage), nr in sorted(rounds.items()):
        print(f"  {c}_{stage:9s} {nr:4d} rounds")
    if a.dry_run:
        print("\n--dry-run: nothing written")
        return

    t0 = time.time()
    df = pd.read_csv(TRAIN_TSV, sep="\t")
    print("\nBuilding features (uses the cached ViennaRNA block if present) ...")
    X = build_features(df.sequence.tolist(), use_structure=True, do_pf=True,
                       cache_tag="train")
    missing = [f for f in meta["features"] if f not in X.columns]
    if missing:
        raise ValueError(f"feature mismatch: {len(missing)} columns the shipped "
                         f"model needs are absent, e.g. {missing[:5]}")
    X = X[meta["features"]]

    total_mb = 0.0
    for seed in a.seeds:
        for c in meta["cells"]:
            for stage in STAGES:
                rows, target = rows_for(df, c, stage)
                params = dict(PARAMS[stage], seed=seed, bagging_seed=seed,
                              feature_fraction_seed=seed)
                model = lgb.train(params,
                                  lgb.Dataset(X.iloc[rows], label=target[rows]),
                                  num_boost_round=rounds[(c, stage)])
                path = os.path.join(a.artifacts, f"{c}_{stage}_s{seed}.txt")
                model.save_model(path)
                total_mb += os.path.getsize(path) / 1e6
        print(f"  seed {seed} done ({time.time() - t0:.0f}s elapsed)")

    # Does the seed-42 member reproduce the booster already shipped?
    if 42 in a.seeds:
        same = []
        for c in meta["cells"]:
            for stage in STAGES:
                old = os.path.join(a.artifacts, f"{c}_{stage}.txt")
                new = os.path.join(a.artifacts, f"{c}_{stage}_s42.txt")
                if os.path.exists(old):
                    with open(old, "rb") as f1, open(new, "rb") as f2:
                        same.append(f1.read() == f2.read())
        if same and all(same):
            print(f"\ncheck: all {len(same)} seed-42 boosters are byte-identical "
                  f"to the shipped single-seed files")
        else:
            print(f"\ncheck: {sum(same)}/{len(same)} seed-42 boosters match the "
                  f"shipped files byte-for-byte. A mismatch is expected only if "
                  f"LightGBM differs from the version that wrote them; the "
                  f"ensemble is still valid, but say so when reporting.")

    shutil.copy(meta_path, os.path.join(a.artifacts,
                                        os.path.basename(BACKUP)))
    meta["seeds"] = list(a.seeds)
    meta["seed_ensemble"] = {
        "members": len(a.seeds),
        "averaging": "mean of the three head predictions, which is identical to "
                     "the mean of the composed log2 because the composition is "
                     "affine in all three",
        "rounds_source": "model_files of the single-seed calibration.json, "
                         "verbatim",
        "expected_gain": "+0.89 cluster / +0.47 family, measured on branch-A OOF "
                         "(harness/ml/08-bohdan-seed-ensemble-and-m2-blend.md); "
                         "an estimate for this A+G model, not a measurement of it",
    }
    with open(meta_path, "w") as fh:
        json.dump(meta, fh, indent=2)

    print(f"Wrote {len(a.seeds) * 9} boosters, {total_mb:.1f} MB")
    print(f"Updated {meta_path} (key 'seeds'); previous file kept as "
          f"{os.path.basename(BACKUP)}")
    print(f"Revert: remove the 'seeds' key from calibration.json")
    print(f"Verify now:  .venv/bin/python src/predict.py --self-test")
    print(f"Elapsed {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
