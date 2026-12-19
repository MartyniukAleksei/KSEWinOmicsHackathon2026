"""Branch rank — the same features as branch A, a ranking objective instead of L2.

Plan D, `harness/team/08-plan-D-rank-objective.md`.

Blocks 1, 2 and 4 are purely rank-based, and block 3 is a function of rho among
actives, so all 75 points are decided by order rather than by value. Branch A
nevertheless minimises L2, spending capacity on reproducing -5.8 for a dead
element, which the scorer pays nothing for.

Two estimators, both on branch A's 2117 features plus the 111 SAR descriptors —
the input is deliberately unchanged, so that whatever moves is attributable to
the objective and not to new features:

  D1  LGBMRanker, graded relevance: 0 for inactive, 1..5 for quintiles of log2
      among that cell's actives. NDCG with graded labels optimises separating
      actives from dead (block 1) and ordering the actives (block 2) at once,
      weighted toward the top of the list, which is what the scorer measures.

  D2  Three regressors trained directly on the pairwise differences, folded back
      into per-cell columns by the sum-zero solution. Measured earlier: dedicated
      delta models reach rho 0.641 on mtubes-tcell against M0's 0.572. As an
      additive term on top of M0 this loses more on blocks 1 and 2 than it gains
      on block 4, so it is published as its own matrix and the per-column stack
      decides whether to take it.

Ranker output is an arbitrary score, not log2. It is mapped onto branch A's own
per-column location and scale before being written, the same z-match that
`work/ft/blend_check.py` uses, so the matrix can be blended without the scale
mismatch that makes `oof_best.npy` incomparable with the pipeline's own output.

Contract: writes `artifacts/oof_rank_<protocol>.npy` and
`artifacts/oof_delta_<protocol>.npy`, both (1686, 3), log2 scale, columns in
`cv.OOF_COLUMNS` order. Reports no score of its own — hand them to
`src/check_oof.py`.

Run:
    .venv/bin/python src/branch_rank.py --protocol cluster --seed 42
    .venv/bin/python src/branch_rank.py --self-test
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import CELLS, PAIRS  # noqa: E402
from cv import SEED, load_folds  # noqa: E402

TRAIN_TSV = "Data/WinOmicsHack_YP_IRES_train.tsv"
FOLDS_NPZ = "artifacts/folds.npz"
N_GRADES = 5


def build_X(df: pd.DataFrame) -> np.ndarray:
    """Branch A's features plus the SAR descriptors. Nothing new."""
    from features import build_features
    from sar_features import build_sar_features
    seqs = df["sequence"].tolist()
    F = build_features(seqs, cache_tag="train").to_numpy(dtype=np.float32)
    S = build_sar_features(seqs).to_numpy(dtype=np.float32)
    return np.hstack([F, S])


def grade(y: np.ndarray, active: np.ndarray) -> np.ndarray:
    """0 for inactive, 1..N_GRADES for quantiles of y among actives.

    lambdarank needs integer relevance, and quantiles are a rank normalisation in
    their own right — the raw log2 scale carries no information the ranker can use.
    """
    g = np.zeros(len(y), dtype=int)
    if active.sum() >= N_GRADES:
        qs = np.quantile(y[active], np.linspace(0, 1, N_GRADES + 1)[1:-1])
        g[active] = np.searchsorted(qs, y[active], side="right") + 1
    elif active.sum() > 0:
        g[active] = N_GRADES
    return g


def _zmatch(col: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Put `col` on `ref`'s location and scale, order untouched."""
    m = np.isfinite(col)
    out = np.full_like(col, np.nan, dtype=float)
    if m.sum() < 2:
        return out
    cs = col[m].std()
    z = (col[m] - col[m].mean()) / (cs if cs > 1e-12 else 1.0)
    rm = np.isfinite(ref)
    out[m] = z * ref[rm].std() + ref[rm].mean()
    return out


def fit_rank(X: np.ndarray, df: pd.DataFrame, protocol: str,
             seed: int) -> np.ndarray:
    import lightgbm as lgb
    splits = load_folds(FOLDS_NPZ, protocol)
    oof = np.full((len(df), len(CELLS)), np.nan)
    for i, c in enumerate(CELLS):
        y = df[f"log2_{c}"].to_numpy(dtype=float)
        ok = np.isfinite(y)
        act = (df[f"active_{c}"] == 1).to_numpy() & ok
        for k, (tr, va) in enumerate(splits):
            tr = tr[ok[tr]]
            va_ok = va[ok[va]]
            if len(tr) < 50 or len(va_ok) == 0:
                continue
            g = grade(y[tr], act[tr])
            mdl = lgb.LGBMRanker(
                objective="lambdarank", metric="ndcg",
                n_estimators=600, learning_rate=0.03, num_leaves=15,
                min_child_samples=10, feature_fraction=0.3,
                bagging_fraction=0.8, bagging_freq=1,
                lambdarank_truncation_level=300,
                label_gain=[0, 1, 3, 7, 15, 31],
                random_state=seed + k, verbose=-1)
            mdl.fit(X[tr], g, group=[len(tr)])
            oof[va_ok, i] = mdl.predict(X[va_ok])
    return oof


def fit_delta(X: np.ndarray, df: pd.DataFrame, protocol: str,
              seed: int) -> np.ndarray:
    """Three delta regressors, folded into per-cell columns (sum-zero)."""
    import lightgbm as lgb
    splits = load_folds(FOLDS_NPZ, protocol)
    D = np.full((len(df), len(PAIRS)), np.nan)
    for j, (a, b) in enumerate(PAIRS):
        ya = df[f"log2_{a}"].to_numpy(dtype=float)
        yb = df[f"log2_{b}"].to_numpy(dtype=float)
        ok = np.isfinite(ya) & np.isfinite(yb)
        d = ya - yb
        for k, (tr, va) in enumerate(splits):
            tr = tr[ok[tr]]
            va_ok = va[ok[va]]
            if len(tr) < 50 or len(va_ok) == 0:
                continue
            mdl = lgb.LGBMRegressor(
                n_estimators=600, learning_rate=0.03, num_leaves=15,
                min_child_samples=10, feature_fraction=0.3,
                bagging_fraction=0.8, bagging_freq=1,
                random_state=seed + k, verbose=-1)
            mdl.fit(X[tr], d[tr])
            D[va_ok, j] = mdl.predict(X[va_ok])
    return sum_zero(np.nan_to_num(D, nan=0.0))


def sum_zero(D: np.ndarray) -> np.ndarray:
    """Per-cell offsets whose differences reproduce D, centred on zero.

    With PAIRS = (mt,tc), (mt,hp), (tc,hp) the least-squares solution under the
    sum-zero constraint is this closed form; asserted in the self-test rather
    than trusted.
    """
    d_mt, d_mh, d_th = D[:, 0], D[:, 1], D[:, 2]
    o = np.column_stack([(d_mt + d_mh) / 3.0,
                         (-d_mt + d_th) / 3.0,
                         (-d_mh - d_th) / 3.0])
    return o - o.mean(axis=0, keepdims=True)


def _self_test() -> None:
    # grading
    y = np.array([-5.0, -4.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0])
    a = y > 0
    g = grade(y, a)
    assert (g[~a] == 0).all(), g
    assert g[a].min() >= 1 and g[a].max() <= N_GRADES, g
    assert (np.diff(g[a]) >= 0).all(), "grades must be monotone in y"

    # sum-zero: differences of the offsets must reproduce the input deltas
    rng = np.random.default_rng(0)
    base = rng.normal(size=(200, 3))
    D = np.column_stack([base[:, 0] - base[:, 1], base[:, 0] - base[:, 2],
                         base[:, 1] - base[:, 2]])
    o = sum_zero(D)
    for j, (x, z) in enumerate([(0, 1), (0, 2), (1, 2)]):
        err = np.abs((o[:, x] - o[:, z]) - (D[:, j] - D[:, j].mean())).max()
        assert err < 1e-9, (j, err)

    # z-match preserves order and lands on the reference's moments
    col = rng.normal(size=300) * 7 + 3
    ref = rng.normal(size=300) * 0.4 - 1
    out = _zmatch(col, ref)
    assert abs(out.std() - ref.std()) < 1e-9
    assert abs(out.mean() - ref.mean()) < 1e-9
    assert (np.argsort(out) == np.argsort(col)).all()
    print("branch_rank self-test PASSED  (grading, sum-zero, z-match)")


# --------------------------------------------------------- final fit + branch
# Everything below is the shipping path: models fitted on all 1686 rows, weights
# on local disk, and a branch object with the three members src/predict.py
# expects. The CV functions above stay as they are — they produce the OOF the
# blend weights were measured on, and nothing here may change them.

RANK_DIR = "artifacts/rank"
DELTA_DIR = "artifacts/delta"


def _lgb_rank_params(seed: int) -> dict:
    return dict(objective="lambdarank", metric="ndcg", n_estimators=600,
                learning_rate=0.03, num_leaves=15, min_child_samples=10,
                feature_fraction=0.3, bagging_fraction=0.8, bagging_freq=1,
                lambdarank_truncation_level=300,
                label_gain=[0, 1, 3, 7, 15, 31], random_state=seed, verbose=-1)


def _lgb_reg_params(seed: int) -> dict:
    return dict(n_estimators=600, learning_rate=0.03, num_leaves=15,
                min_child_samples=10, feature_fraction=0.3,
                bagging_fraction=0.8, bagging_freq=1, random_state=seed,
                verbose=-1)


def fit_final(seed: int = SEED) -> None:
    """Fit on all rows and write boosters plus a manifest for each branch."""
    import lightgbm as lgb
    df = pd.read_csv(TRAIN_TSV, sep="\t")
    X = build_X(df)
    feats = list(build_feature_names(df))
    assert X.shape[1] == len(feats), (X.shape, len(feats))

    os.makedirs(RANK_DIR, exist_ok=True)
    manifest = {"kind": "rank", "seed": seed, "cells": list(CELLS),
                "n_features": X.shape[1], "features": feats, "models": {}}
    for c in CELLS:
        y = df[f"log2_{c}"].to_numpy(dtype=float)
        ok = np.isfinite(y)
        act = (df[f"active_{c}"] == 1).to_numpy() & ok
        g = grade(y[ok], act[ok])
        m = lgb.LGBMRanker(**_lgb_rank_params(seed))
        m.fit(X[ok], g, group=[int(ok.sum())])
        path = os.path.join(RANK_DIR, f"{c}.txt")
        m.booster_.save_model(path)
        manifest["models"][c] = os.path.basename(path)
    with open(os.path.join(RANK_DIR, "manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=2)
    print(f"  wrote {RANK_DIR}/ ({len(CELLS)} boosters)")

    os.makedirs(DELTA_DIR, exist_ok=True)
    dmanifest = {"kind": "delta", "seed": seed, "cells": list(CELLS),
                 "pairs": [list(p) for p in PAIRS], "n_features": X.shape[1],
                 "features": feats, "models": {}}
    for a, b in PAIRS:
        ya = df[f"log2_{a}"].to_numpy(dtype=float)
        yb = df[f"log2_{b}"].to_numpy(dtype=float)
        ok = np.isfinite(ya) & np.isfinite(yb)
        m = lgb.LGBMRegressor(**_lgb_reg_params(seed))
        m.fit(X[ok], (ya - yb)[ok])
        path = os.path.join(DELTA_DIR, f"{a}__{b}.txt")
        m.booster_.save_model(path)
        dmanifest["models"][f"{a}__{b}"] = os.path.basename(path)
    with open(os.path.join(DELTA_DIR, "manifest.json"), "w") as fh:
        json.dump(dmanifest, fh, indent=2)
    print(f"  wrote {DELTA_DIR}/ ({len(PAIRS)} boosters)")


def build_feature_names(df: pd.DataFrame) -> list[str]:
    from features import build_features
    from sar_features import build_sar_features
    seqs = df["sequence"].tolist()[:1]
    F = build_features(seqs, cache_tag="names_probe")
    S = build_sar_features(seqs)
    return list(F.columns) + list(S.columns)


class _LgbBranchBase:
    """Shared loading and featurisation for the two LightGBM-based branches."""

    dir_default = ""

    def __init__(self, name: str, ckpt_dir: str | None = None, **_ignored):
        self.name = name
        self.ckpt_dir = ckpt_dir or self.dir_default
        self._loaded = None

    def available(self) -> bool:
        return os.path.exists(os.path.join(self.ckpt_dir, "manifest.json"))

    def why_unavailable(self) -> str:
        return (f"no manifest.json in {self.ckpt_dir}/ "
                f"(run src/branch_rank.py --fit-final)")

    def load(self):
        import lightgbm as lgb
        if self._loaded is None:
            with open(os.path.join(self.ckpt_dir, "manifest.json")) as fh:
                man = json.load(fh)
            boosters = {k: lgb.Booster(model_file=os.path.join(self.ckpt_dir, v))
                        for k, v in man["models"].items()}
            self._loaded = (man, boosters)
        return self._loaded

    def _features(self, sequences) -> np.ndarray:
        import hashlib
        from features import build_features
        from sar_features import build_sar_features
        man, _ = self.load()
        tag = "infer_" + hashlib.sha256(
            "".join(sequences).encode()).hexdigest()[:12]
        F = build_features(list(sequences), use_structure=True, do_pf=True,
                           cache_tag=tag)
        S = build_sar_features(list(sequences))
        X = np.hstack([F.to_numpy(dtype=np.float32),
                       S.to_numpy(dtype=np.float32)])
        if X.shape[1] != man["n_features"]:
            raise ValueError(
                f"{self.name}: feature count {X.shape[1]} does not match the "
                f"{man['n_features']} the model was trained on")
        return X


class RankBranch(_LgbBranchBase):
    """LGBMRanker per cell. Output is a ranking score, not log2.

    Monotone in the quantity the scorer ranks, which is all blocks 1, 2 and 4
    need; predict.py z-scores it before weighting, and the shared calibration
    puts the blend back on the log2 scale afterwards.
    """

    dir_default = RANK_DIR

    def predict_log2(self, sequences, cells) -> dict:
        _, boosters = self.load()
        X = self._features(sequences)
        missing = [c for c in cells if c not in boosters]
        if missing:
            raise ValueError(f"{self.name}: no head for {missing}")
        return {c: np.asarray(boosters[c].predict(X), dtype=float) for c in cells}


class DeltaBranch(_LgbBranchBase):
    """Three pairwise-difference models, folded into per-cell columns.

    Trained on y_a - y_b directly, which under the family-disjoint protocol is
    the part that transfers: block 4 holds up across a family boundary while
    block 1 collapses.
    """

    dir_default = DELTA_DIR

    def predict_log2(self, sequences, cells) -> dict:
        man, boosters = self.load()
        X = self._features(sequences)
        pairs = [tuple(p) for p in man["pairs"]]
        D = np.column_stack([boosters[f"{a}__{b}"].predict(X) for a, b in pairs])
        o = sum_zero(np.asarray(D, dtype=float))
        col = {c: o[:, i] for i, c in enumerate(man["cells"])}
        missing = [c for c in cells if c not in col]
        if missing:
            raise ValueError(f"{self.name}: no column for {missing}")
        return {c: col[c] for c in cells}


def make_rank_branch(**spec):
    spec.setdefault("name", "rank")
    return RankBranch(**spec)


def make_delta_branch(**spec):
    spec.setdefault("name", "delta")
    return DeltaBranch(**spec)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--protocol", default="cluster",
                    choices=("cluster", "family", "lofo"))
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--which", default="both", choices=("rank", "delta", "both"))
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--fit-final", action="store_true",
                    help="fit on all rows and write the shipping weights")
    a = ap.parse_args()
    if a.self_test:
        _self_test()
        return
    if a.fit_final:
        print("branch_rank: fitting final models on all 1686 rows")
        fit_final(a.seed)
        return

    t0 = time.time()
    df = pd.read_csv(TRAIN_TSV, sep="\t")
    print(f"branch_rank  protocol={a.protocol}  seed={a.seed}")
    X = build_X(df)
    print(f"  features {X.shape}")
    ref = np.load("artifacts/oof_variantA.npy")

    if a.which in ("rank", "both"):
        r = fit_rank(X, df, a.protocol, a.seed)
        r = np.column_stack([_zmatch(r[:, i], ref[:, i]) for i in range(3)])
        p = f"artifacts/oof_rank_{a.protocol}.npy"
        np.save(p, r)
        print(f"  wrote {p} {r.shape}")

    if a.which in ("delta", "both"):
        d = fit_delta(X, df, a.protocol, a.seed)
        d = np.column_stack([_zmatch(d[:, i], ref[:, i]) for i in range(3)])
        p = f"artifacts/oof_delta_{a.protocol}.npy"
        np.save(p, d)
        print(f"  wrote {p} {d.shape}")

    print(f"  {time.time() - t0:.0f}s total. Score with src/check_oof.py.")


if __name__ == "__main__":
    main()
