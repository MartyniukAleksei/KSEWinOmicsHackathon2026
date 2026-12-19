"""Evaluate a branch under both CV protocols, across seeds.

AGENTS.md rule 6: a result is two numbers and a seed count, never one. This
produces exactly that — cluster-CV and family-CV, mean +/- std over
config.SEEDS — in the format harness/ml/02-experiment-log.md expects.

Run:  .venv/bin/python src/evaluate.py
Writes artifacts/oof_<protocol>_seed<k>.npy and prints the log block.
"""

from __future__ import annotations

import sys

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, "src")
from config import CELLS, SEEDS  # noqa: E402
from cv import PROTOCOLS, load_folds  # noqa: E402
from features import build_features  # noqa: E402
from scoring import score  # noqa: E402

BASE_PARAMS = dict(
    objective="regression", metric="rmse", learning_rate=0.03, num_leaves=31,
    min_data_in_leaf=20, feature_fraction=0.3, bagging_fraction=0.8,
    bagging_freq=1, lambda_l2=5.0, verbosity=-1, num_threads=8,
)
N_ROUNDS = 1500
EARLY_STOP = 100


def oof_predictions(X: pd.DataFrame, df: pd.DataFrame, folds, seed: int) -> dict:
    params = dict(BASE_PARAMS, seed=seed, bagging_seed=seed, feature_fraction_seed=seed)
    oof = {c: np.full(len(df), np.nan) for c in CELLS}
    for c in CELLS:
        y = df[f"log2_{c}"].to_numpy(dtype=float)
        measured = np.isfinite(y)
        for tr, va in folds:
            trm = tr[measured[tr]]
            vam = va[measured[va]]
            if trm.size < 50 or vam.size == 0:
                continue
            valid = [lgb.Dataset(X.iloc[vam], label=y[vam])] if vam.size > 10 else None
            model = lgb.train(
                params, lgb.Dataset(X.iloc[trm], label=y[trm]),
                num_boost_round=N_ROUNDS,
                valid_sets=valid,
                callbacks=[lgb.early_stopping(EARLY_STOP, verbose=False)] if valid else None)
            oof[c][va] = model.predict(X.iloc[va], num_iteration=model.best_iteration)
    return oof


def as_submission(df: pd.DataFrame, yhat: dict) -> pd.DataFrame:
    out = df[["guid"]].copy()
    for c in CELLS:
        v = yhat[c].copy()
        v[~np.isfinite(v)] = 0.0  # unscored rows still need a positive placeholder
        out[f"rel_{c}"] = np.power(2.0, np.clip(v, -30, 30))
    return out


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--protocols", nargs="+", default=list(PROTOCOLS),
                    choices=list(PROTOCOLS),
                    help="which fold sets from artifacts/folds.npz to run")
    args = ap.parse_args()

    df = pd.read_csv("Data/WinOmicsHack_YP_IRES_train.tsv", sep="\t")
    truth = df[["guid"] + [f"log2_{c}" for c in CELLS]]
    X = build_features(df.sequence.tolist(), use_structure=True,
                       do_pf=True, cache_tag="train")

    summary: dict[str, dict[str, list]] = {}

    for pname in args.protocols:
        folds = load_folds(protocol=pname, guids=df.guid.to_numpy())
        sizes = [len(va) for _, va in folds]
        print(f"\n{'=' * 72}\nPROTOCOL {pname}  —  {len(folds)} folds, "
              f"validation sizes {sizes}\n{'=' * 72}", flush=True)
        per_block: dict[str, list] = {f"block{i}": [] for i in (1, 2, 3, 4)}
        per_block["total"] = []

        for seed in SEEDS:
            oof = oof_predictions(X, df, folds, seed)
            r = score(as_submission(df, oof), truth)
            for k in per_block:
                per_block[k].append(r[k])
            np.save(f"artifacts/oof_{pname}_seed{seed}.npy",
                    np.vstack([oof[c] for c in CELLS]))
            print(f"  seed {seed}:  B1 {r['block1']:5.2f}  B2 {r['block2']:5.2f}  "
                  f"B3 {r['block3']:5.2f}  B4 {r['block4']:5.2f}  "
                  f"total {r['total']:6.2f}", flush=True)

        summary[pname] = per_block

    print(f"\n{'=' * 72}\nEXPERIMENT LOG BLOCK\n{'=' * 72}")
    for pname, pb in summary.items():
        parts = []
        for k in ("block1", "block2", "block3", "block4"):
            parts.append(f"{k[-1]}{np.mean(pb[k]):6.2f}")
        tot = np.array(pb["total"])
        print(f"{pname + '-CV:':12s} " + "  ".join(
            f"B{p[0]} {float(p[1:]):5.2f}" for p in parts)
            + f"  total {tot.mean():6.2f}  ({len(SEEDS)} seeds, +/-{tot.std():.2f})")

    if "cluster" in summary:
        base = float(np.mean(summary["cluster"]["total"]))
        for pname, pb in summary.items():
            if pname == "cluster":
                continue
            print(f"\ngap, cluster -> {pname}: "
                  f"{float(np.mean(pb['total'])) - base:+.2f} points")


if __name__ == "__main__":
    main()
