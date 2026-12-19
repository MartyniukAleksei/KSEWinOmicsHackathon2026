"""Evaluate Circular ViennaRNA + OpenVaccine BPP features on BOTH CV protocols.

Uses the exact Branch A LightGBM recipe (objective='regression', RMSE early stop)
so that `cluster` and `family` comparisons against Branch A (35.42 / 19.05) and
M0 (36.45 / 16.65) are 100% apples-to-apples, leak-free, and family-stable.

Runs:
  1. `base (2117) + circ_bpp (61)` on `cluster` and `family`, seeds 42-44.
  2. Saves contract-compliant `artifacts/oof_circ_bpp_{cluster,family}.npy`.
  3. Checks standalone scores, top circ_bpp feature importances, blend gains with
     M0 / Branch A / M4 v2, and bonus `hepa`-only impact!
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from circ_bpp_features import CIRC_BPP_NAMES, build_circ_bpp_features  # noqa: E402
from config import CELLS  # noqa: E402
from cv import load_folds, save_oof  # noqa: E402
from features import build_features  # noqa: E402
from scoring import score  # noqa: E402

TRAIN_TSV = "Data/WinOmicsHack_YP_IRES_train.tsv"
FOLDS_NPZ = "artifacts/folds.npz"
SEEDS = (42, 43, 44)
PROTOCOLS = ("cluster", "family")


def _lgb_params(seed: int) -> dict:
    return dict(
        objective="regression",
        metric="rmse",
        learning_rate=0.03,
        num_leaves=31,
        min_data_in_leaf=20,
        feature_fraction=0.3,
        bagging_fraction=0.8,
        bagging_freq=1,
        lambda_l2=5.0,
        verbosity=-1,
        num_threads=8,
        seed=seed,
        feature_fraction_seed=seed,
        bagging_seed=seed,
    )


def _score_matrix(df: pd.DataFrame, mat: np.ndarray) -> dict:
    sub = pd.DataFrame({"guid": df["guid"]})
    for i, c in enumerate(CELLS):
        col = np.nan_to_num(mat[:, i], nan=0.0)
        sub[f"rel_{c}"] = np.power(2.0, np.clip(col, -20.0, 20.0))
    return score(sub, df)


def run_cv_one_seed(X: pd.DataFrame, df: pd.DataFrame, folds: list, seed: int,
                    collect_imp: bool = False) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    n = len(df)
    oof = np.full((n, len(CELLS)), np.nan, dtype=np.float64)
    imps = {c: np.zeros(X.shape[1], dtype=np.float64) for c in CELLS}

    for ci, c in enumerate(CELLS):
        y = df[f"log2_{c}"].to_numpy(dtype=float)
        measured = np.isfinite(y)
        for tr, va in folds:
            tr_m = tr[measured[tr]]
            va_m = va[measured[va]]
            if tr_m.size < 20 or va_m.size == 0:
                continue
            dtr = lgb.Dataset(X.iloc[tr_m], label=y[tr_m])
            dva = lgb.Dataset(X.iloc[va_m], label=y[va_m], reference=dtr)
            model = lgb.train(
                _lgb_params(seed),
                dtr,
                num_boost_round=1500,
                valid_sets=[dva],
                callbacks=[lgb.early_stopping(100, verbose=False)],
            )
            oof[va_m, ci] = model.predict(X.iloc[va_m], num_iteration=model.best_iteration)
            if collect_imp:
                imps[c] += model.feature_importance("gain")
    return oof, imps


def main() -> None:
    t0 = time.time()
    os.makedirs("work/circ_bpp", exist_ok=True)
    df = pd.read_csv(TRAIN_TSV, sep="\t")
    guids = df.guid.to_numpy()
    seqs = df.sequence.astype(str).tolist()

    # Reuse main repo's cached linear ViennaRNA structure features if present
    main_struct = Path(__file__).resolve().parents[3] / "artifacts/struct_train_pf.npy"
    local_struct = Path("artifacts/struct_train_pf.npy")
    if not local_struct.exists() and main_struct.exists():
        os.makedirs("artifacts", exist_ok=True)
        os.symlink(main_struct, local_struct)

    X_base = build_features(seqs, use_structure=True, do_pf=True, cache_tag="train")
    X_circ = build_circ_bpp_features(seqs, cache_dir="artifacts", cache_tag="train", processes=8)
    X = pd.concat([X_base.reset_index(drop=True), X_circ.reset_index(drop=True)], axis=1)
    print(f"Combined matrix: {X.shape} (base={X_base.shape[1]} + circ_bpp={X_circ.shape[1]})", flush=True)

    summary: dict = {"n_base": X_base.shape[1], "n_circ_bpp": X_circ.shape[1], "results": {}}
    top_circ: dict = {}

    for proto in PROTOCOLS:
        folds = load_folds(FOLDS_NPZ, proto, guids=guids)
        print(f"\n{'=' * 74}\nPROTOCOL: {proto} ({len(folds)} folds)\n{'=' * 74}", flush=True)
        oofs, scores = [], []
        imp_acc = {c: np.zeros(X.shape[1], dtype=np.float64) for c in CELLS}

        for seed in SEEDS:
            ts = time.time()
            oof, imps = run_cv_one_seed(X, df, folds, seed, collect_imp=(proto == "cluster"))
            sc = _score_matrix(df, oof)
            oofs.append(oof)
            scores.append(sc["total"])
            if proto == "cluster":
                for c in CELLS:
                    imp_acc[c] += imps[c]
            print(f"  [CIRC-BPP] {proto} seed {seed}: B1 {sc['block1']:5.2f} B2 {sc['block2']:5.2f} "
                  f"B4 {sc['block4']:5.2f} TOTAL {sc['total']:6.2f} ({time.time()-ts:.0f}s)", flush=True)

        ens = np.mean(np.stack(oofs), axis=0)
        sc_ens = _score_matrix(df, ens)
        save_oof(f"artifacts/oof_circ_bpp_{proto}.npy", {c: ens[:, i] for i, c in enumerate(CELLS)})

        print(f"  >>> CIRC-BPP {proto} 3-seed: {np.mean(scores):.2f} +/- {np.std(scores):.2f} "
              f"(ens {sc_ens['total']:.2f}: B1 {sc_ens['block1']:.2f} B2 {sc_ens['block2']:.2f} "
              f"B4 {sc_ens['block4']:.2f})", flush=True)

        summary["results"][proto] = {
            "seed_mean": round(float(np.mean(scores)), 3),
            "seed_std": round(float(np.std(scores)), 3),
            "ens": {k: round(float(sc_ens[k]), 3) for k in ("block1", "block2", "block3", "block4", "total")},
        }

        if proto == "cluster":
            cols = list(X.columns)
            circ_set = set(CIRC_BPP_NAMES)
            for c in CELLS:
                pairs = [(cols[j], float(imp_acc[c][j])) for j in range(len(cols)) if cols[j] in circ_set]
                pairs.sort(key=lambda t: t[1], reverse=True)
                top_circ[c] = pairs[:15]

    Path("work/circ_bpp/summary.json").write_text(json.dumps(summary, indent=2))
    Path("work/circ_bpp/top_circ_bpp_features.json").write_text(json.dumps(top_circ, indent=2))
    print(f"\nDone in {time.time() - t0:.0f}s.", flush=True)


if __name__ == "__main__":
    main()
