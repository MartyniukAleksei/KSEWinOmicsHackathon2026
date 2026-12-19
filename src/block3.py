"""Block 3: what is actually reachable, and how to calibrate for it.

The leaflet defines R_hi_c as the log2 RMSE, on the BENCHMARK true actives, of the
constant predictor kappa_c. Decompose that constant's error:

    R_hi^2 = sigma_b^2 + b^2

  sigma_b = std of y over benchmark actives
  b       = mean(y over benchmark actives) - kappa_c   (unknown bias, train vs benchmark)

For an affine-calibrated prediction centred on kappa_c with correlation rho to the
truth among actives, the best achievable error is

    RMSE(rho) = sqrt( R_hi^2 (1 - rho^2) + b^2 rho^2 )

  b = 0  -> RMSE = R_hi * sqrt(1 - rho^2)      (optimistic; no train/benchmark shift)
  rho -> 1 -> RMSE -> |b|                       (bias is the floor)

So block 3 is NOT a separate modelling problem. It is a function of rho on actives,
which is exactly what block 2 scores. Improving block 2 pays twice.

Run: .venv/bin/python src/block3.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from config import per_cell_weight
from scoring import CELLS, KAPPA, R_HI, R_LO

# Measured on variant A out-of-fold predictions (src/baseline.py).
RHO_NOW = {"mtubes": 0.196, "tcell": 0.309, "hepa": 0.467}


def rmse_at(rho: float, r_hi: float, bias: float = 0.0) -> float:
    rho = min(max(rho, 0.0), 1.0)
    return float(np.sqrt(r_hi ** 2 * (1 - rho ** 2) + bias ** 2 * rho ** 2))


def block3_points(rmse: float, r_hi: float) -> float:
    return per_cell_weight("block3") * float(
        min(max((r_hi - rmse) / (r_hi - R_LO), 0.0), 1.0))


def calibrate(yhat: np.ndarray, rho: float, cell: str,
              active_mask: np.ndarray | None = None) -> np.ndarray:
    """Analytic calibration: centre on kappa, scale so the spread matches rho * R_hi.

    This is the variance-optimal affine map when the benchmark actives have
    std R_hi around kappa. It cannot be fitted on train CV, because train actives
    are more dispersed than the benchmark by construction.
    """
    m = np.ones(len(yhat), dtype=bool) if active_mask is None else active_mask
    sd = float(np.std(yhat[m]))
    if sd <= 0:
        return np.full_like(yhat, KAPPA[cell])
    scale = rho * R_HI[cell] / sd
    return KAPPA[cell] + scale * (yhat - float(np.mean(yhat[m])))


def main() -> None:
    print("=" * 74)
    print("BLOCK 3 AS A FUNCTION OF RHO ON ACTIVES  (bias b = 0, the optimistic case)")
    print("=" * 74)
    grid = [0.0, 0.2, 0.3, 0.467, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]
    rows = []
    for rho in grid:
        row = {"rho": rho}
        tot = 0.0
        for c in CELLS:
            p = block3_points(rmse_at(rho, R_HI[c]), R_HI[c])
            row[c] = round(p, 2)
            tot += p
        row["block3"] = round(tot, 2)
        row["block2"] = round(
            sum(per_cell_weight("block2") * min(max(rho, 0.0), 1.0) for _ in CELLS), 2)
        rows.append(row)
    print(pd.DataFrame(rows).to_string(index=False))

    print()
    print("=" * 74)
    print("WHERE VARIANT A STANDS NOW (per-cell measured rho)")
    print("=" * 74)
    tot_now = 0.0
    for c in CELLS:
        rho = RHO_NOW[c]
        r = rmse_at(rho, R_HI[c])
        p = block3_points(r, R_HI[c])
        tot_now += p
        print(f"  {c:7s} rho={rho:.3f}  best RMSE={r:.4f}  (R_hi={R_HI[c]:.4f}) "
              f"-> {p:.2f} / 5")
    print(f"  TOTAL projected block 3 with correct calibration: {tot_now:.2f} / 15")
    print("  Measured on the train proxy without calibration:   0.00 / 15")

    print()
    print("=" * 74)
    print("SENSITIVITY TO THE UNKNOWN TRAIN/BENCHMARK BIAS b")
    print("=" * 74)
    print("b is mean(benchmark actives) - kappa. We cannot observe it.")
    print(f"{'b':>6} " + " ".join(f"{f'rho={r}':>10}" for r in [0.3, 0.5, 0.7, 0.9]))
    for b in [0.0, 0.05, 0.10, 0.20, 0.30]:
        cells = []
        for rho in [0.3, 0.5, 0.7, 0.9]:
            tot = sum(block3_points(rmse_at(rho, R_HI[c], b), R_HI[c]) for c in CELLS)
            cells.append(f"{tot:10.2f}")
        print(f"{b:6.2f} " + " ".join(cells))
    print("\nRows are total block-3 points out of 15.")
    print("Bias hurts most exactly where rho is high: at rho -> 1 the floor is |b|.")


if __name__ == "__main__":
    main()
