import sys, os
import numpy as np
sys.path.insert(0, os.path.abspath("work/review")); sys.path.insert(0, os.path.abspath("src"))
from score_oof import sc, line, load
from config import CELLS

for proto in ("cluster", "family"):
    mats = [load(f"artifacts/oof_{proto}_seed{s}.npy") for s in range(42, 47)]
    tots = [sc(m)["total"] for m in mats]
    print(f"\n--- {proto} ---")
    print(f"mean of 5 single-seed totals : {np.mean(tots):6.3f} +/- {np.std(tots):.3f}")
    # 1. average in log2 space
    print(line(sc(np.mean(mats, axis=0)), "avg of 5 seeds (log2 mean)"))
    # 2. average of per-cell ranks (monotone, keeps b1/b2; b4 shape changes)
    rk = np.zeros_like(mats[0])
    for m in mats:
        for i in range(len(CELLS)):
            o = np.argsort(np.argsort(m[:, i]))
            rk[:, i] += o / (len(o) - 1)
    rk /= len(mats)
    print(line(sc(rk), "avg of 5 seeds (rank mean)"))
