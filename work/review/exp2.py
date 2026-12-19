import sys, os
import numpy as np
sys.path.insert(0, os.path.abspath("work/review")); sys.path.insert(0, os.path.abspath("src"))
from score_oof import sc, line, load
from config import CELLS

def ens(proto):
    return np.mean([load(f"artifacts/oof_{proto}_seed{s}.npy") for s in range(42,47)], axis=0)

for proto in ("cluster","family"):
    base = ens(proto)
    z = (base - base.mean(0)) / base.std(0)
    print(f"\n=== {proto} === base(5-seed ens) tot {sc(base)['total']:.2f}")
    # A: add hepa head signal to mtubes & tcell heads
    for a in (-0.3,-0.15,0.15,0.3,0.5):
        m = base.copy()
        m[:,0] = base[:,0] + a*base.std(0)[0]*z[:,2]
        m[:,1] = base[:,1] + a*base.std(0)[1]*z[:,2]
        print(line(sc(m), f"mt,tc += {a:+.2f}*hepa"))
    # B: shared + residual shrink/expand
    for nu in (0.6,0.8,1.2,1.5):
        shared = z.mean(1, keepdims=True)
        m = base.mean(0) + base.std(0)*(shared + nu*(z - shared))
        print(line(sc(m), f"shared + {nu:.1f}*residual"))
