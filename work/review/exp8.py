import sys, os
import numpy as np
sys.path.insert(0, os.path.abspath("work/review")); sys.path.insert(0, os.path.abspath("src"))
from score_oof import sc, line, load
def z(a): return (a-a.mean(0))/a.std(0)
def mix(A,B,w):
    w=np.asarray(w,float); return A.mean(0)+A.std(0)*((1-w)*z(A)+w*z(B))

proto="cluster"
A  = np.mean([load(f"artifacts/oof_{proto}_seed{s}.npy") for s in range(42,47)],axis=0)
M2 = np.mean([load(f"artifacts/oof_m2_{proto}_seed{s}.npy") for s in range(42,47)],axis=0)
G  = load("artifacts/oof_variantG.npy")
CB = np.where(~np.isfinite(load(f"artifacts/oof_circ_bpp_{proto}.npy")), A, load(f"artifacts/oof_circ_bpp_{proto}.npy"))
print(line(sc(A), "A ens"))
print(line(sc(load('artifacts/oof_best.npy')), "oof_best (shipped A+G, 1 seed, leaky ES)"))
base = mix(A,M2,[.4,.4,0])
print(line(sc(base), "A ens + 0.4*M2(mt,tc)"))
for g in (0.15,0.25,0.35):
    print(line(sc(mix(base,G,[g]*3)), f"  + {g:.2f}*variantG"))
stack = mix(base, CB, [.25]*3)
print(line(sc(stack), "A ens + 0.4*M2(mt,tc) + 0.25*circ_bpp"))
for g in (0.15,0.25):
    print(line(sc(mix(stack,G,[g]*3)), f"  + {g:.2f}*variantG"))
