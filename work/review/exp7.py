import sys, os
import numpy as np
sys.path.insert(0, os.path.abspath("work/review")); sys.path.insert(0, os.path.abspath("src"))
from score_oof import sc, line, load
def z(a): return (a-a.mean(0))/a.std(0)

for proto in ("cluster","family"):
    A  = np.mean([load(f"artifacts/oof_{proto}_seed{s}.npy") for s in range(42,47)],axis=0)
    M2 = np.mean([load(f"artifacts/oof_m2_{proto}_seed{s}.npy") for s in range(42,47)],axis=0)
    base = A.mean(0) + A.std(0)*((1-np.array([.4,.4,0]))*z(A) + np.array([.4,.4,0])*z(M2))
    print(f"\n######## {proto} ########  A_ens {sc(A)['total']:.2f}   A+0.4*M2(mt,tc) {sc(base)['total']:.2f}")
    for tag in ("sar_lgb","sar_xgb","circ_bpp","rnafm_v2"):
        p = f"artifacts/oof_{tag}_{proto}.npy"
        if not os.path.exists(p): continue
        B = load(p); bad = ~np.isfinite(B)
        B = np.where(bad, A, B)                     # fill the 88 missing-hepa rows from A
        print(line(sc(B), f"{tag} (NaN<-A, {int(bad.sum())} cells)"))
        for w in (0.25, 0.4):
            m = base.mean(0) + base.std(0)*((1-w)*z(base) + w*z(B))
            print(line(sc(m), f"   + {w:.2f}*{tag} on top of base"))
