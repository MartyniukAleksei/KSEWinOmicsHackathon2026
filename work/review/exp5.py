import sys, os
import numpy as np
sys.path.insert(0, os.path.abspath("work/review")); sys.path.insert(0, os.path.abspath("src"))
from score_oof import sc, line, load

def ens(tag, proto):
    return np.mean([load(f"artifacts/oof_{tag}{proto}_seed{s}.npy") for s in range(42,47)], axis=0)
def z(a): return (a-a.mean(0))/a.std(0)

for proto in ("cluster","family"):
    A = ens("", proto); M2 = ens("m2_", proto)
    S4 = load(f"artifacts/oof_s4_A_both_{proto}.npy")
    print(f"\n########## {proto} ##########   A ens = {sc(A)['total']:.2f}")
    zA, zM, zS = z(A), z(M2), z(S4)
    # per-cell weights: blend M2 only into mtubes/tcell
    for w in (0.2,0.3,0.4,0.5):
        ww = np.array([w,w,0.0])
        m = A.mean(0) + A.std(0)*((1-ww)*zA + ww*zM)
        print(line(sc(m), f"M2 into mt,tc only  w={w:.1f}"))
    # three-way
    for w,v in ((0.2,0.3),(0.3,0.3),(0.2,0.5),(0.3,0.5)):
        m = A.mean(0) + A.std(0)*((1-w-v)*zA + w*zM + v*zS)
        print(line(sc(m), f"A + {w:.1f}*M2 + {v:.1f}*S4"))
    print(line(sc(A.mean(0)+A.std(0)*(0.7*zA+0.3*zS)), "A + 0.3*S4 (no M2)"))
