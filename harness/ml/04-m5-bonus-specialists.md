# M5 bonus specialists — 19 Dec 2026

Each cell has three sequence-only LightGBM heads (full log2 regression,
activity classification, active-only regression). Mix and calibration are
chosen out of fold. CV uses the exact `artifacts/folds.npz` assignments and
seeds 42–46. Scores below are **bonus** blocks 1–3, 3 points each, so each
cell has 9 possible points. The baseline comparison applies the same
out-of-fold calibration to the main model's OOF column.

| Protocol | Cell | M5 mean ± std | Main mean ± std | Delta |
|---|---|---:|---:|---:|
| cluster | mtubes | 2.05 ± 0.06 | 1.82 ± 0.08 | +0.23 |
| cluster | tcell | 3.60 ± 0.07 | 3.15 ± 0.03 | +0.45 |
| cluster | hepa | 3.65 ± 0.06 | 3.54 ± 0.02 | +0.11 |
| family | mtubes | 0.29 ± 0.16 | 0.45 ± 0.02 | −0.16 |
| family | tcell | 0.00 ± 0.00 | 0.00 ± 0.00 | +0.00 |
| family | hepa | 2.96 ± 0.07 | 2.89 ± 0.05 | +0.08 |

The two strict failures are material. Picornaviridae is held out as a family
fold, leaving only three training actives in mtubes and tcell. In tcell,
out-of-fold calibration becomes numerically unstable: seed 42 active RMSE
534.664, seed 43 RMSE 58.050. `src/check_oof.py` flags the mtubes family
matrix because its truth correlation is only 0.083. This is lack of transfer
signal, not evidence of a good unseen-family model. Do not blend the family
mtubes/tcell matrices into the main model.

All three cluster OOF matrices and the hepa family matrix were independently
checked with `src/check_oof.py`. Shape, row order, log2 scale, and fold coverage passed.
The validator warns that these are single-column matrices, so its /75 score
is not applicable. It also permits 88 predictions where hepa truth is missing
because the scorer ignores those labels; this differs from the stricter lane
contract and should be stated when sharing the files.

Block 3 on the training proxy is mostly zero even for valid models; the
projected block-3 numbers in `work/m5/cv.log` are optimistic model-based
calculations, not measured points. The cluster hepa ensemble is an exception:
its measured block 3 is 0.11 bonus points. The final decision on a bonus
submission should use the named target cell and both protocols, and retain
the weak family result in the presentation.
