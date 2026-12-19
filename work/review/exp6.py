import sys, os
import numpy as np
sys.path.insert(0, os.path.abspath("work/review")); sys.path.insert(0, os.path.abspath("src"))
from score_oof import sc, line, load
def z(a): return (a-a.mean(0))/a.std(0)
def mix(A, B, w):   # w per cell
    ww = np.asarray(w, float)
    return A.mean(0) + A.std(0)*((1-ww)*z(A) + ww*z(B))

print("PAIRED PER-SEED: A_s  vs  A_s + w*M2_s into mtubes,tcell only\n")
for proto in ("cluster","family"):
    print(f"--- {proto} ---")
    for w in (0.3, 0.4, 0.5):
        d=[]
        for s in range(42,47):
            A = load(f"artifacts/oof_{proto}_seed{s}.npy")
            M = load(f"artifacts/oof_m2_{proto}_seed{s}.npy")
            d.append(sc(mix(A,M,[w,w,0]))["total"] - sc(A)["total"])
        print(f"  w={w:.1f}  delta per seed {['%+.2f'%x for x in d]}   mean {np.mean(d):+.2f} +/- {np.std(d):.2f}"
              f"   wins {sum(x>0 for x in d)}/5")
print("\nFINER GRID on the 5-seed ensembles (w_mtubes, w_tcell, w_hepa=0)")
E = {p: (np.mean([load(f"artifacts/oof_{p}_seed{s}.npy") for s in range(42,47)],axis=0),
         np.mean([load(f"artifacts/oof_m2_{p}_seed{s}.npy") for s in range(42,47)],axis=0)) for p in ("cluster","family")}
for w in (0.4,0.5,0.6,0.7,0.8,1.0):
    r = {p: sc(mix(*E[p], [w,w,0]))["total"] for p in E}
    print(f"  w={w:.1f}   cluster {r['cluster']:6.2f} ({r['cluster']-35.25:+.2f})   family {r['family']:6.2f} ({r['family']-17.34:+.2f})")
