"""Factual EDA of the IRES training table.

Prints only measured facts. No modelling, no imputation.
Run: .venv/bin/python src/eda.py
"""

import numpy as np
import pandas as pd

CELLS = ["mtubes", "tcell", "hepa"]
PAIRS = [("mtubes", "tcell"), ("mtubes", "hepa"), ("tcell", "hepa")]
TRAIN = "Data/WinOmicsHack_YP_IRES_train.tsv"


def hr(title):
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


def main():
    df = pd.read_csv(TRAIN, sep="\t")

    hr("SHAPE AND IDENTITY")
    print(f"rows                 {len(df)}")
    print(f"cols                 {df.shape[1]}")
    print(f"unique guid          {df.guid.nunique()}")
    print(f"unique sequence      {df.sequence.nunique()}")
    print(f"unique cluster       {df.cluster.nunique()}")

    hr("MISSING VALUES PER COLUMN")
    miss = df.isna().sum()
    print(miss[miss > 0].to_string() if (miss > 0).any() else "none")

    hr("SEQUENCE SANITY")
    lens = df.sequence.str.len()
    print(f"length column matches len(sequence): {(lens == df.length).all()}")
    print(f"min/median/max length: {lens.min()} / {int(lens.median())} / {lens.max()}")
    alphabet = set("".join(df.sequence.head(300)))
    print(f"alphabet (first 300 seqs): {sorted(alphabet)}")
    full_alpha = set()
    for s in df.sequence:
        full_alpha |= set(s)
    print(f"alphabet (all): {sorted(full_alpha)}")

    hr("LOG2 COLUMNS ARE DERIVED FROM REL")
    for c in CELLS:
        m = df[f"rel_{c}"].notna()
        delta = (np.log2(df.loc[m, f"rel_{c}"]) - df.loc[m, f"log2_{c}"]).abs().max()
        print(f"{c:7s} max |log2(rel) - log2_col| = {delta:.3e}")

    hr("TARGET DISTRIBUTION PER CELL TYPE")
    rows = []
    for c in CELLS:
        y = df[f"log2_{c}"]
        m = y.notna()
        rows.append({
            "cell": c,
            "measured": int(m.sum()),
            "missing": int((~m).sum()),
            "active(r>1)": int((y[m] > 0).sum()),
            "pi (share active)": round(float((y[m] > 0).mean()), 4),
            "y mean": round(float(y[m].mean()), 3),
            "y std": round(float(y[m].std()), 3),
            "y min": round(float(y[m].min()), 3),
            "y max": round(float(y[m].max()), 3),
        })
    print(pd.DataFrame(rows).to_string(index=False))

    hr("KAPPA: MEAN TRAIN log2 OF TRUE ACTIVES (leaflet constant check)")
    for c in CELLS:
        y = df[f"log2_{c}"]
        act = y[y > 0]
        print(f"{c:7s} n_active={len(act):4d}  kappa_hat={act.mean():.4f}  "
              f"RMSE of constant kappa on actives={np.sqrt(((act - act.mean()) ** 2).mean()):.4f}")

    hr("CROSS-CELL CORRELATION OF log2 ACTIVITY (rows measured in both)")
    corr = df[[f"log2_{c}" for c in CELLS]].corr(method="spearman")
    print(corr.round(3).to_string())

    hr("BLOCK 4 TARGET: DISTRIBUTION OF PAIRWISE DELTAS")
    print("Delta = y_a - y_b. Block 4 scores Spearman(predicted delta, measured delta).")
    rows = []
    for a, b in PAIRS:
        d = df[f"log2_{a}"] - df[f"log2_{b}"]
        m = d.notna()
        rows.append({
            "pair": f"{a}-{b}",
            "n": int(m.sum()),
            "mean": round(float(d[m].mean()), 3),
            "std": round(float(d[m].std()), 3),
            "min": round(float(d[m].min()), 3),
            "max": round(float(d[m].max()), 3),
            "|d|>1 share": round(float((d[m].abs() > 1).mean()), 3),
        })
    print(pd.DataFrame(rows).to_string(index=False))
    print("\nIf delta std is large, a cell-type-blind model scores ~0 on block 4 (21 pts).")

    hr("CLUSTER STRUCTURE (grouped CV unit)")
    sizes = df.cluster.value_counts()
    print(f"clusters: {len(sizes)}   singletons: {int((sizes == 1).sum())}   "
          f"largest: {int(sizes.max())}")
    print("cluster size histogram:")
    print(sizes.value_counts().sort_index().to_string())

    hr("TAXONOMY COVERAGE")
    for col in ["organism", "approx_organism", "family"]:
        print(f"\n--- {col} (top 12 of {df[col].nunique()} distinct, "
              f"{int(df[col].isna().sum())} missing) ---")
        print(df[col].value_counts().head(12).to_string())

    hr("n_celltypes_measured / n_celltypes_active")
    print(df.n_celltypes_measured.value_counts().sort_index().to_string())
    print()
    print(df.n_celltypes_active.value_counts().sort_index().to_string())


if __name__ == "__main__":
    main()
