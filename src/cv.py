"""Cross-validation protocols, materialised once so every lane shares them.

Lane S2. Writes `artifacts/folds.npz`, which the other lanes depend on, with
three fold assignments over the 1686 training rows:

  cluster  GroupKFold on sequence-identity cluster. The protocol all our
           earlier numbers were measured on. Kept so they stay comparable, and
           optimistic: 1.11 sequences per cluster means it is close to a random
           split.
  family   Family-disjoint. An annotated family never straddles folds;
           unannotated rows are grouped by cluster instead of being lumped into
           one block, which would otherwise swamp every fold.
  lofo     Picornaviridae alone in fold 0 (706 rows, 42% of the data), the rest
           split by cluster. AGENTS.md rule 4 asks for exactly this.

Representation: one integer per row giving its validation fold, so training is
`fold != k` and validation is `fold == k`. Compact, order-explicit, and it
cannot disagree with itself the way two index lists can.

Read it back with `load_folds("artifacts/folds.npz", "lofo")`.

Run:  .venv/bin/python src/cv.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

SEED = 42
N_FOLDS = 5
TRAIN_TSV = "Data/WinOmicsHack_YP_IRES_train.tsv"
FOLDS_NPZ = "artifacts/folds.npz"

#: Families given a fold of their own under the `lofo` protocol.
HELD_OUT_FAMILIES: tuple[str, ...] = ("Picornaviridae",)

PROTOCOLS: tuple[str, ...] = ("cluster", "family", "lofo")


def _grouped_fold_ids(groups: np.ndarray, n_folds: int) -> np.ndarray:
    idx = np.arange(len(groups))
    out = np.full(len(groups), -1, dtype=np.int8)
    for k, (_, va) in enumerate(GroupKFold(n_splits=n_folds).split(idx, groups=groups)):
        out[va] = k
    return out


def cluster_fold_ids(df: pd.DataFrame, n_folds: int = N_FOLDS) -> np.ndarray:
    return _grouped_fold_ids(df.cluster.to_numpy(), n_folds)


def family_fold_ids(df: pd.DataFrame, n_folds: int = N_FOLDS) -> np.ndarray:
    """Family-disjoint folds.

    Unannotated rows carry no family, and 594 of them in one group would decide
    the split on their own, so they are grouped by cluster — family-disjoint
    where a family is known, cluster-disjoint where it is not.
    """
    fam = df.family.astype("object").where(df.family.notna(), None).to_numpy()
    clu = df.cluster.astype(str).to_numpy()
    groups = np.array([f if f is not None else f"unannotated_{c}"
                       for f, c in zip(fam, clu)], dtype=object)
    return _grouped_fold_ids(groups, n_folds)


def lofo_fold_ids(df: pd.DataFrame,
                  held_out: tuple[str, ...] = HELD_OUT_FAMILIES,
                  n_folds: int = N_FOLDS) -> np.ndarray:
    """Each named family alone in its own fold; everything else split by cluster."""
    fam = df.family.fillna("__unannotated__").to_numpy()
    out = np.full(len(df), -1, dtype=np.int8)
    k = 0
    for f in held_out:
        m = fam == f
        if m.sum():
            out[m] = k
            k += 1
    rest = np.flatnonzero(out < 0)
    if rest.size:
        sub = _grouped_fold_ids(df.cluster.to_numpy()[rest], max(2, n_folds - k))
        out[rest] = sub + k
    return out


BUILDERS = {"cluster": cluster_fold_ids,
            "family": family_fold_ids,
            "lofo": lofo_fold_ids}


def as_splits(fold_ids: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """Fold ids -> the (train, validation) pairs scikit-learn style code wants."""
    idx = np.arange(len(fold_ids))
    return [(idx[fold_ids != k], idx[fold_ids == k])
            for k in range(int(fold_ids.max()) + 1)]


def build(df: pd.DataFrame | None = None, path: str = FOLDS_NPZ) -> dict:
    if df is None:
        df = pd.read_csv(TRAIN_TSV, sep="\t")
    payload = {name: BUILDERS[name](df) for name in PROTOCOLS}
    for name, ids in payload.items():
        assert (ids >= 0).all(), f"{name}: some rows were left unassigned"
    payload["guid"] = df.guid.to_numpy().astype("U")  # so a reader can verify order
    payload["seed"] = np.array([SEED])
    np.savez_compressed(path, **payload)
    return payload


def load_folds(path: str = FOLDS_NPZ, protocol: str = "cluster",
               guids: np.ndarray | None = None):
    """Load one protocol's splits, checking the row order if guids are given."""
    with np.load(path, allow_pickle=False) as z:
        if protocol not in z:
            raise KeyError(f"{protocol!r} not in {path}; have {sorted(z.files)}")
        ids = z[protocol]
        if guids is not None and not np.array_equal(z["guid"], guids.astype("U")):
            raise ValueError(f"{path} was built for a different row order")
    return as_splits(ids)


def main() -> None:
    df = pd.read_csv(TRAIN_TSV, sep="\t")
    payload = build(df)
    print(f"wrote {FOLDS_NPZ}  —  {len(df)} rows, seed {SEED}\n")

    cells = [c for c in ("mtubes", "tcell", "hepa") if f"log2_{c}" in df.columns]
    for name in PROTOCOLS:
        ids = payload[name]
        splits = as_splits(ids)
        sizes = [len(va) for _, va in splits]
        print(f"{name:8s} {len(splits)} folds, validation sizes {sizes}")

        seen = np.concatenate([va for _, va in splits])
        assert len(set(seen)) == len(df), f"{name}: rows not covered exactly once"
        for k, (tr, va) in enumerate(splits):
            assert not set(tr) & set(va), f"{name} fold {k}: train and validation overlap"

        thin = []
        for k, (tr, _) in enumerate(splits):
            for c in cells:
                y = df[f"log2_{c}"].to_numpy(dtype=float)
                n_act = int(((y[tr] > 0) & np.isfinite(y[tr])).sum())
                if n_act < 20:
                    thin.append(f"fold {k} {c}: {n_act} actives in train")
        for line in thin:
            print(f"         ! {line}")
    print("\nall protocols cover every row exactly once, with no train/val overlap")
    print("a '!' line means that fold cannot teach that cell type — read its score\n"
          "as a floor, not as the model's ability")


if __name__ == "__main__":
    main()


# ----------------------------------------------------- the OOF file contract
# The lane contract (harness/team/01-lanes-final-night.md) fixes the shape at
# (1686, 3), columns in CELLS order, log2 scale. Our first files were written
# transposed; these two helpers are the only place that needs to know.

OOF_COLUMNS: tuple[str, ...] = ("mtubes", "tcell", "hepa")


def save_oof(path: str, yhat: dict, n_rows: int = 1686) -> None:
    """Write an OOF matrix in the contracted (rows, cells) orientation."""
    arr = np.column_stack([np.asarray(yhat[c], dtype=np.float64)
                           for c in OOF_COLUMNS])
    if arr.shape != (n_rows, len(OOF_COLUMNS)):
        raise ValueError(f"{path}: expected {(n_rows, len(OOF_COLUMNS))}, got {arr.shape}")
    np.save(path, arr)


def load_oof(path: str, n_rows: int = 1686) -> dict:
    """Read an OOF matrix as {cell: vector}, accepting either orientation.

    Transposing silently would be worse than refusing: a (3, 1686) file read as
    (1686, 3) does not fail, it just scores nonsense.
    """
    arr = np.load(path)
    if arr.shape == (n_rows, len(OOF_COLUMNS)):
        pass
    elif arr.shape == (len(OOF_COLUMNS), n_rows):
        arr = arr.T
    else:
        raise ValueError(f"{path}: shape {arr.shape} is neither "
                         f"{(n_rows, len(OOF_COLUMNS))} nor its transpose")
    return {c: arr[:, i] for i, c in enumerate(OOF_COLUMNS)}
