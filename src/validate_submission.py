"""Validate a submission against its input CSV; optionally replay inference twice.

Usage:
  .venv/bin/python src/validate_submission.py input.csv submission_StayHard.csv
  .venv/bin/python src/validate_submission.py input.csv submission_StayHard.csv --replay
"""

from __future__ import annotations

import argparse
import itertools
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from config import CELLS


def validate(input_path: Path, output_path: Path, replay: bool = False) -> None:
    source = pd.read_csv(input_path)
    output = pd.read_csv(output_path)
    required_input = ("guid", "sequence")
    required_output = (*required_input, *(f"rel_{cell}" for cell in CELLS))

    for name in required_input:
        if name not in source:
            raise ValueError(f"input is missing {name}")
    if tuple(output.columns) != required_output:
        raise ValueError(f"output columns {tuple(output.columns)} != {required_output}")
    if len(source) != len(output):
        raise ValueError(f"row count {len(output)} != input {len(source)}")
    if len(source) == 0:
        raise ValueError("input is empty")
    if source.guid.isna().any() or source.guid.duplicated().any():
        raise ValueError("input GUIDs must be present and unique")
    for name in required_input:
        if not source[name].equals(output[name]):
            raise ValueError(f"output {name} differs from input, including row order")

    values = output[[f"rel_{cell}" for cell in CELLS]].to_numpy(dtype=float)
    if not np.isfinite(values).all() or not (values > 0).all():
        raise ValueError("all prediction ratios must be finite and strictly positive")
    logs = np.log2(values)
    for a, b in itertools.combinations(range(len(CELLS)), 2):
        spread = float(np.std(logs[:, a] - logs[:, b]))
        if spread <= 0:
            raise ValueError(f"prediction difference {CELLS[a]}-{CELLS[b]} is constant")
        print(f"std(log2 {CELLS[a]}-{CELLS[b]}) = {spread:.6g}")

    if replay:
        predictor = Path(__file__).with_name("predict.py")
        with tempfile.TemporaryDirectory(prefix="winomics-replay-") as tmp:
            first, second = Path(tmp) / "first.csv", Path(tmp) / "second.csv"
            for dest in (first, second):
                subprocess.run([sys.executable, str(predictor), str(input_path), str(dest)],
                               check=True)
            if first.read_bytes() != second.read_bytes():
                raise ValueError("two predict.py runs are not byte-identical")
            if first.read_bytes() != output_path.read_bytes():
                raise ValueError("submission differs from repeatable predict.py output")
        print("repeat inference: byte-identical to submission")

    print(f"VALID submission: {len(output)} rows, {len(CELLS)} cell types")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="CSV with guid and sequence")
    parser.add_argument("submission", type=Path, help="CSV with predictions")
    parser.add_argument("--replay", action="store_true", help="run predict.py twice and compare bytes")
    args = parser.parse_args()
    validate(args.input, args.submission, replay=args.replay)


if __name__ == "__main__":
    main()
