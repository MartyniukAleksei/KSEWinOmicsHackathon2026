"""Score OOF matrices and test cheap post-hoc ideas. Read-only on artifacts/."""
import sys, os, glob
import numpy as np, pandas as pd
sys.path.insert(0, os.path.abspath("src"))
from config import CELLS, KAPPA, R_HI, R_LO
from scoring import score
from cv import load_oof

df = pd.read_csv("Data/WinOmicsHack_YP_IRES_train.tsv", sep="\t")
TRUTH = df[["guid"] + [f"log2_{c}" for c in CELLS]].copy()

def sc(arr, name=""):
    """arr: (1686,3) log2-scale predictions -> score dict"""
    pred = pd.DataFrame({"guid": df.guid})
    for i, c in enumerate(CELLS):
        pred[f"rel_{c}"] = np.exp2(np.clip(arr[:, i], -30, 30))
    r = score(pred, TRUTH)
    return r

def line(r, name):
    pc = r["per_cell"]
    rhos = "/".join(f"{pc[c]['spearman_active']:+.3f}" for c in CELLS)
    return (f"{name:34s} b1 {r['block1']:6.2f}  b2 {r['block2']:5.2f}  "
            f"b3 {r['block3']:5.2f}  b4 {r['block4']:6.2f}  tot {r['total']:6.2f}   rho_act {rhos}")

def load(p):
    d = load_oof(p)
    return np.column_stack([d[c] for c in CELLS])

if __name__ == "__main__":
    for p in sys.argv[1:]:
        print(line(sc(load(p)), os.path.basename(p)))
