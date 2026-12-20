"""Modular, flag-gated 5-seed ablation runner for new sequence feature families.

Evaluates any combination of new feature blocks stacked onto the frozen base
matrix from `src/features.py` using the exact honest inner-ES LightGBM protocol
from `src/evaluate.py` and the frozen folds from `artifacts/folds.npz`.

Available feature flags (each independently ablatable):
  --motifs    Tier-A hepatocyte-axis motifs (`src/features_motifs.py`, 16 cols)
  --local     Local 20-nt dinucleotide-normalised window grid (`src/features_local.py`, 80 cols)
  --junction  3'-end high-res bins & backsplice-junction (`src/features_3p_junction.py`, 42 cols)
  --circ-bpp  Circular RNA folding + OpenVaccine BPP (`src/circ_bpp_features.py`, 61 cols)

Run examples:
  .venv/bin/python src/branch_newfeat.py --motifs --protocols cluster family lofo
  .venv/bin/python src/branch_newfeat.py --local --protocols cluster family lofo
  .venv/bin/python src/branch_newfeat.py --junction --protocols cluster family lofo
"""

from __future__ import annotations

import argparse
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, "src")
from config import CELLS, SEEDS  # noqa: E402
from cv import PROTOCOLS, load_folds, save_oof  # noqa: E402
from evaluate import as_submission, oof_predictions  # noqa: E402
from features import build_features  # noqa: E402
from scoring import score  # noqa: E402


def build_augmented_features(
    seqs: list[str],
    use_motifs: bool = False,
    use_local: bool = False,
    use_junction: bool = False,
    use_circ_bpp: bool = False,
    cache_tag: str = "train",
) -> pd.DataFrame:
    X = build_features(seqs, use_structure=True, do_pf=True, cache_tag=cache_tag)
    extra: list[pd.DataFrame] = []

    if use_motifs:
        from features_motifs import motif_tier_a

        m, nm = motif_tier_a(seqs)
        assert np.isfinite(m).all(), "non-finite in features_motifs"
        extra.append(pd.DataFrame(m, columns=nm, dtype=np.float32))
        print(f"  + tier-A motifs    {len(nm):5d}", flush=True)

    if use_local:
        from features_local import local_grid

        t0 = time.time()
        m, nm = local_grid(seqs)
        assert np.isfinite(m).all(), "non-finite in features_local"
        extra.append(pd.DataFrame(m, columns=nm, dtype=np.float32))
        print(f"  + local grid       {len(nm):5d}  ({time.time() - t0:.1f}s)", flush=True)

    if use_junction:
        from features_3p_junction import end3_junction_features

        m, nm = end3_junction_features(seqs)
        assert np.isfinite(m).all(), "non-finite in features_3p_junction"
        extra.append(pd.DataFrame(m, columns=nm, dtype=np.float32))
        print(f"  + 3'-end/junction  {len(nm):5d}", flush=True)

    if use_circ_bpp:
        from circ_bpp_features import build_circ_bpp_features

        dfc = build_circ_bpp_features(seqs, cache_tag=cache_tag)
        assert np.isfinite(dfc.to_numpy()).all(), "non-finite in circ_bpp"
        extra.append(dfc)
        print(f"  + circ_bpp         {dfc.shape[1]:5d}", flush=True)

    if extra:
        X = pd.concat([X] + extra, axis=1)
        X = X.loc[:, ~X.columns.duplicated()]
    print(f"  FINAL FEATURES     {X.shape[1]:5d}", flush=True)
    return X


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--motifs", action="store_true")
    ap.add_argument("--local", action="store_true")
    ap.add_argument("--junction", action="store_true")
    ap.add_argument("--circ-bpp", action="store_true")
    ap.add_argument("--protocols", nargs="+", default=["cluster", "family", "lofo"],
                    choices=list(PROTOCOLS))
    ap.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    ap.add_argument("--save-prefix", default=None,
                    help="if set, saves OOFs as artifacts/oof_<prefix>_<proto>_seed<k>.npy")
    args = ap.parse_args()

    df = pd.read_csv("Data/WinOmicsHack_YP_IRES_train.tsv", sep="\t")
    truth = df[["guid"] + [f"log2_{c}" for c in CELLS]]

    t0 = time.time()
    X = build_augmented_features(
        df.sequence.tolist(),
        use_motifs=args.motifs,
        use_local=args.local,
        use_junction=args.junction,
        use_circ_bpp=args.circ_bpp,
        cache_tag="train",
    )

    tag_parts = [
        name for flag, name in (
            (args.motifs, "motifs"),
            (args.local, "local"),
            (args.junction, "junction"),
            (args.circ_bpp, "circ_bpp"),
        ) if flag
    ]
    tag = "+".join(tag_parts) if tag_parts else "base"

    summary: dict[str, dict] = {}
    for pname in args.protocols:
        folds = load_folds(protocol=pname, guids=df.guid.to_numpy())
        print(f"\n{'=' * 72}\nFEATURES [{tag}] | PROTOCOL {pname}\n{'=' * 72}", flush=True)
        pb = {k: [] for k in ("block1", "block2", "block3", "block4", "total")}
        rhos = {c: [] for c in CELLS}
        b1c = {c: [] for c in CELLS}
        oofs = []

        for seed in args.seeds:
            oof = oof_predictions(X, df, folds, seed, outer_es=False)
            oofs.append(oof)
            r = score(as_submission(df, oof), truth)
            for k in pb:
                pb[k].append(r[k])
            for c in CELLS:
                rhos[c].append(r["per_cell"][c]["spearman_active"])
                b1c[c].append(r["per_cell"][c]["block1"])
            if args.save_prefix:
                save_oof(f"artifacts/oof_{args.save_prefix}_{pname}_seed{seed}.npy", oof, len(df))
            print(f"  seed {seed}:  B1 {r['block1']:5.2f}  B2 {r['block2']:5.2f}  "
                  f"B3 {r['block3']:5.2f}  B4 {r['block4']:5.2f}  total {r['total']:6.2f}  "
                  f"[hepa_rho={r['per_cell']['hepa']['spearman_active']:+.3f} "
                  f"hepa_B1={r['per_cell']['hepa']['block1']:.2f}]", flush=True)

        ens = {c: np.mean([o[c] for o in oofs], axis=0) for c in CELLS}
        r_ens = score(as_submission(df, ens), truth)
        summary[pname] = (pb, rhos, b1c, r_ens)

    print(f"\n{'=' * 72}\nEXPERIMENT LOG BLOCK [{tag}]\n{'=' * 72}")
    for pname, (pb, rhos, b1c, r_ens) in summary.items():
        tot = np.array(pb["total"])
        print(f"{pname + '-CV:':12s} "
              f"B1 {np.mean(pb['block1']):5.2f}  B2 {np.mean(pb['block2']):5.2f}  "
              f"B3 {np.mean(pb['block3']):5.2f}  B4 {np.mean(pb['block4']):5.2f}  "
              f"total {tot.mean():6.2f}  ({len(args.seeds)} seeds, +/-{tot.std():.2f})  "
              f"[5-seed ens: {r_ens['total']:6.2f}, hepa_rho: {np.mean(rhos['hepa']):+.3f}+/-{np.std(rhos['hepa']):.3f}]")
        for c in CELLS:
            print(f"  {c:7s}: B1 {np.mean(b1c[c]):5.2f}  rho_act {np.mean(rhos[c]):+.3f}+/-{np.std(rhos[c]):.3f}")

    print(f"\nDone in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
