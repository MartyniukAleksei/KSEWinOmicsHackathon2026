import sys, os
import numpy as np
sys.path.insert(0, os.path.abspath("work/review")); sys.path.insert(0, os.path.abspath("src"))
from score_oof import sc, line, load
from scipy.stats import spearmanr

def ens(tag, proto):
    return np.mean([load(f"artifacts/oof_{tag}{proto}_seed{s}.npy") for s in range(42,47)], axis=0)

for proto in ("cluster","family"):
    print(f"\n########## {proto} ##########")
    A  = ens("", proto); M2 = ens("m2_", proto)
    for s in range(42,47):
        print(line(sc(load(f"artifacts/oof_m2_{proto}_seed{s}.npy")), f"m2 seed{s}"))
    print(line(sc(A),  "A  (5-seed ens)"))
    print(line(sc(M2), "M2 (5-seed ens)"))
    # correlation of the two branches, per cell
    for i,c in enumerate(("mtubes","tcell","hepa")):
        print(f"   corr(A,M2) {c}: spearman {spearmanr(A[:,i],M2[:,i]).statistic:+.3f}")
    # z-space blend
    zA = (A-A.mean(0))/A.std(0); zM = (M2-M2.mean(0))/M2.std(0)
    for w in (0.2,0.3,0.4,0.5,0.6):
        m = A.mean(0) + A.std(0)*((1-w)*zA + w*zM)
        print(line(sc(m), f"blend A+{w:.1f}*M2 (z-space)"))
