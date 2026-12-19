import sys, os, glob
import numpy as np
sys.path.insert(0, os.path.abspath("work/review")); sys.path.insert(0, os.path.abspath("src"))
from score_oof import sc, line, load

for p in sorted(glob.glob("artifacts/oof_*.npy")):
    n = os.path.basename(p)[4:-4]
    if "seed" in n or "bonus" in n: continue
    try:
        a = load(p)
    except Exception as e:
        print(f"{n:34s} SKIP {e}"); continue
    if not np.all(np.isfinite(a)):
        print(f"{n:34s} SKIP non-finite in {int((~np.isfinite(a)).sum())} cells"); continue
    print(line(sc(a), n))
