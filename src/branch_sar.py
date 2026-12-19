"""SAR-enhanced LightGBM & XGBoost branch on both CV protocols (cluster + family).

Combines the existing 2117 sequence+structure features (src/features.py) with
the new biological SAR features (src/sar_features.py: ITAFs, PPT/Yn-Xm-AUG,
uORFs, 18S rRNA complementarity, regional composition/skew/entropy).

Trains two distinct tree families (LightGBM leaf-wise + XGBoost depth-wise)
with a 2-head (full-range + active-magnitude) composition per cell type on the
exact shared folds (`artifacts/folds.npz`), seeds 42-44, and saves contract-
compliant (1686, len(CELLS)) log2 OOF matrices:
  - artifacts/oof_sar_lgb_{cluster,family}.npy
  - artifacts/oof_sar_xgb_{cluster,family}.npy

Also saves top biological SAR feature importances to work/sar/top_sar_features.json
for the presentation slides.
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
import xgboost as xgb

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import CELLS  # noqa: E402
from cv import load_folds, save_oof  # noqa: E402
from features import build_features  # noqa: E402
from sar_features import build_sar_features  # noqa: E402
from scoring import score  # noqa: E402

TRAIN_TSV = "Data/WinOmicsHack_YP_IRES_train.tsv"
FOLDS_NPZ = "artifacts/folds.npz"
SEEDS = (42, 43, 44)
PROTOCOLS = ("cluster", "family")


def _score_matrix(df: pd.DataFrame, mat: np.ndarray) -> dict:
    sub = pd.DataFrame({"guid": df["guid"]})
    for i, c in enumerate(CELLS):
        col = np.nan_to_num(mat[:, i], nan=0.0)
        sub[f"rel_{c}"] = np.power(2.0, np.clip(col, -20.0, 20.0))
    return score(sub, df)


def _lgb_reg_params(n_rows: int, seed: int) -> dict:
    return {
        "objective": "huber",
        "alpha": 1.5,
        "learning_rate": 0.03,
        "num_leaves": 15 if n_rows < 500 else 31,
        "min_child_samples": 12 if n_rows < 500 else 25,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.25,
        "reg_alpha": 1.0,
        "reg_lambda": 5.0,
        "n_jobs": -1,
        "verbose": -1,
        "seed": seed,
        "feature_fraction_seed": seed,
        "bagging_seed": seed,
    }


def _xgb_reg_params(n_rows: int, seed: int) -> dict:
    return {
        "objective": "reg:pseudohubererror",
        "huber_slope": 1.5,
        "tree_method": "hist",
        "learning_rate": 0.03,
        "max_depth": 3 if n_rows < 500 else 4,
        "min_child_weight": 8 if n_rows < 500 else 15,
        "subsample": 0.8,
        "colsample_bytree": 0.20,
        "reg_alpha": 1.5,
        "reg_lambda": 8.0,
        "nthread": -1,
        "seed": seed,
        "verbosity": 0,
    }


def run_lgb_cv(X: pd.DataFrame, df: pd.DataFrame, folds: list, seed: int,
               collect_imp: bool = False) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    n = len(df)
    oof = np.full((n, len(CELLS)), np.nan, dtype=np.float64)
    imps: dict[str, np.ndarray] = {c: np.zeros(X.shape[1], dtype=np.float64) for c in CELLS}

    for ci, cell in enumerate(CELLS):
        y = df[f"log2_{cell}"].to_numpy(dtype=float)
        p_full = np.full(n, np.nan, dtype=np.float64)
        p_act = np.full(n, np.nan, dtype=np.float64)

        for tr, va in folds:
            tr_m = tr[np.isfinite(y[tr])]
            va_m = va[np.isfinite(y[va])]
            if tr_m.size < 20 or va_m.size == 0:
                continue

            # Full-range regressor
            dtr = lgb.Dataset(X.iloc[tr_m], label=y[tr_m])
            dva = lgb.Dataset(X.iloc[va_m], label=y[va_m], reference=dtr)
            m_full = lgb.train(
                _lgb_reg_params(tr_m.size, seed),
                dtr,
                num_boost_round=1200,
                valid_sets=[dva],
                callbacks=[lgb.early_stopping(50, verbose=False)],
            )
            p_full[va_m] = m_full.predict(X.iloc[va_m])
            if collect_imp:
                imps[cell] += m_full.feature_importance(importance_type="gain")

            # Active-only regressor (targets Block 2 + Block 3)
            tr_a = tr_m[y[tr_m] > 0]
            va_a = va_m[y[va_m] > 0]
            if tr_a.size >= 25:
                dtr_a = lgb.Dataset(X.iloc[tr_a], label=y[tr_a])
                if va_a.size >= 5:
                    dva_a = lgb.Dataset(X.iloc[va_a], label=y[va_a], reference=dtr_a)
                    m_act = lgb.train(
                        _lgb_reg_params(tr_a.size, seed + 100),
                        dtr_a,
                        num_boost_round=800,
                        valid_sets=[dva_a],
                        callbacks=[lgb.early_stopping(40, verbose=False)],
                    )
                else:
                    m_act = lgb.train(
                        _lgb_reg_params(tr_a.size, seed + 100),
                        dtr_a,
                        num_boost_round=150,
                    )
                p_act[va_m] = m_act.predict(X.iloc[va_m])
            else:
                p_act[va_m] = p_full[va_m]

        # Blend full + 0.15 * active (conservative, same direction as M0's lambda=0.10)
        oof[:, ci] = 0.85 * p_full + 0.15 * p_act
    return oof, imps


def run_xgb_cv(X: pd.DataFrame, df: pd.DataFrame, folds: list, seed: int) -> np.ndarray:
    n = len(df)
    oof = np.full((n, len(CELLS)), np.nan, dtype=np.float64)
    X_np = X.to_numpy(dtype=np.float32)

    for ci, cell in enumerate(CELLS):
        y = df[f"log2_{cell}"].to_numpy(dtype=float)
        p_full = np.full(n, np.nan, dtype=np.float64)
        p_act = np.full(n, np.nan, dtype=np.float64)

        for tr, va in folds:
            tr_m = tr[np.isfinite(y[tr])]
            va_m = va[np.isfinite(y[va])]
            if tr_m.size < 20 or va_m.size == 0:
                continue

            dtr = xgb.DMatrix(X_np[tr_m], label=y[tr_m])
            dva = xgb.DMatrix(X_np[va_m], label=y[va_m])
            m_full = xgb.train(
                _xgb_reg_params(tr_m.size, seed),
                dtr,
                num_boost_round=1200,
                evals=[(dva, "val")],
                early_stopping_rounds=50,
                verbose_eval=False,
            )
            p_full[va_m] = m_full.predict(dva)

            tr_a = tr_m[y[tr_m] > 0]
            va_a = va_m[y[va_m] > 0]
            if tr_a.size >= 25:
                dtr_a = xgb.DMatrix(X_np[tr_a], label=y[tr_a])
                if va_a.size >= 5:
                    dva_a = xgb.DMatrix(X_np[va_a], label=y[va_a])
                    m_act = xgb.train(
                        _xgb_reg_params(tr_a.size, seed + 100),
                        dtr_a,
                        num_boost_round=800,
                        evals=[(dva_a, "val")],
                        early_stopping_rounds=40,
                        verbose_eval=False,
                    )
                else:
                    m_act = xgb.train(
                        _xgb_reg_params(tr_a.size, seed + 100),
                        dtr_a,
                        num_boost_round=150,
                        verbose_eval=False,
                    )
                p_act[va_m] = m_act.predict(dva)
            else:
                p_act[va_m] = p_full[va_m]

        oof[:, ci] = 0.85 * p_full + 0.15 * p_act
    return oof


def main() -> None:
    t0 = time.time()
    os.makedirs("work/sar", exist_ok=True)
    df = pd.read_csv(TRAIN_TSV, sep="\t")
    guids = df.guid.to_numpy()
    seqs = df.sequence.astype(str).tolist()

    X_base = build_features(seqs, use_structure=True, do_pf=True, cache_tag="train")
    t_sar = time.time()
    X_sar = build_sar_features(seqs)
    print(f"Built {X_sar.shape[1]} SAR features in {time.time() - t_sar:.1f}s", flush=True)
    X = pd.concat([X_base.reset_index(drop=True), X_sar.reset_index(drop=True)], axis=1)
    print(f"Combined feature matrix: {X.shape}", flush=True)

    summary: dict = {"n_base": X_base.shape[1], "n_sar": X_sar.shape[1], "results": {}}
    top_sar: dict = {}

    for proto in PROTOCOLS:
        folds = load_folds(FOLDS_NPZ, proto, guids=guids)
        print(f"\n{'=' * 74}\nPROTOCOL: {proto} ({len(folds)} folds)\n{'=' * 74}", flush=True)

        lgb_oofs, lgb_scores = [], []
        xgb_oofs, xgb_scores = [], []
        imp_acc = {c: np.zeros(X.shape[1], dtype=np.float64) for c in CELLS}

        for seed in SEEDS:
            ts = time.time()
            oof_l, imps = run_lgb_cv(X, df, folds, seed, collect_imp=(proto == "cluster"))
            sc_l = _score_matrix(df, oof_l)
            lgb_oofs.append(oof_l)
            lgb_scores.append(sc_l["total"])
            if proto == "cluster":
                for c in CELLS:
                    imp_acc[c] += imps[c]
            print(f"  [SAR-LGB] {proto} seed {seed}: B1 {sc_l['block1']:5.2f} B2 {sc_l['block2']:5.2f} "
                  f"B4 {sc_l['block4']:5.2f} TOTAL {sc_l['total']:6.2f} ({time.time()-ts:.0f}s)", flush=True)

            ts = time.time()
            oof_x = run_xgb_cv(X, df, folds, seed)
            sc_x = _score_matrix(df, oof_x)
            xgb_oofs.append(oof_x)
            xgb_scores.append(sc_x["total"])
            print(f"  [SAR-XGB] {proto} seed {seed}: B1 {sc_x['block1']:5.2f} B2 {sc_x['block2']:5.2f} "
                  f"B4 {sc_x['block4']:5.2f} TOTAL {sc_x['total']:6.2f} ({time.time()-ts:.0f}s)", flush=True)

        lgb_mean = np.mean(np.stack(lgb_oofs), axis=0)
        xgb_mean = np.mean(np.stack(xgb_oofs), axis=0)
        sc_lm = _score_matrix(df, lgb_mean)
        sc_xm = _score_matrix(df, xgb_mean)

        save_oof(f"artifacts/oof_sar_lgb_{proto}.npy", {c: lgb_mean[:, i] for i, c in enumerate(CELLS)})
        save_oof(f"artifacts/oof_sar_xgb_{proto}.npy", {c: xgb_mean[:, i] for i, c in enumerate(CELLS)})

        print(f"  >>> SAR-LGB {proto} 3-seed: {np.mean(lgb_scores):.2f} +/- {np.std(lgb_scores):.2f} "
              f"(ens {sc_lm['total']:.2f}: B1 {sc_lm['block1']:.2f} B2 {sc_lm['block2']:.2f} B4 {sc_lm['block4']:.2f})", flush=True)
        print(f"  >>> SAR-XGB {proto} 3-seed: {np.mean(xgb_scores):.2f} +/- {np.std(xgb_scores):.2f} "
              f"(ens {sc_xm['total']:.2f}: B1 {sc_xm['block1']:.2f} B2 {sc_xm['block2']:.2f} B4 {sc_xm['block4']:.2f})", flush=True)

        summary["results"][proto] = {
            "sar_lgb_seed_mean": round(float(np.mean(lgb_scores)), 3),
            "sar_lgb_seed_std": round(float(np.std(lgb_scores)), 3),
            "sar_lgb_ens": {k: round(float(sc_lm[k]), 3) for k in ("block1", "block2", "block3", "block4", "total")},
            "sar_xgb_seed_mean": round(float(np.mean(xgb_scores)), 3),
            "sar_xgb_seed_std": round(float(np.std(xgb_scores)), 3),
            "sar_xgb_ens": {k: round(float(sc_xm[k]), 3) for k in ("block1", "block2", "block3", "block4", "total")},
        }

        if proto == "cluster":
            cols = list(X.columns)
            for c in CELLS:
                sar_pairs = [(cols[j], float(imp_acc[c][j])) for j in range(len(cols)) if cols[j].startswith("sar_")]
                sar_pairs.sort(key=lambda t: t[1], reverse=True)
                top_sar[c] = sar_pairs[:20]

    Path("work/sar/summary.json").write_text(json.dumps(summary, indent=2))
    Path("work/sar/top_sar_features.json").write_text(json.dumps(top_sar, indent=2))
    print(f"\nDone in {time.time() - t0:.0f}s. Saved work/sar/summary.json and top_sar_features.json", flush=True)


if __name__ == "__main__":
    main()
