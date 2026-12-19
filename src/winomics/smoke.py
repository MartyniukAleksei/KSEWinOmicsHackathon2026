"""Verify that a runtime can read a CSV and persist a reproducible result."""

import argparse
import csv
import hashlib
import io
import json
import math
import platform
from pathlib import Path
from statistics import mean


FIXTURE_CELL_TYPES = ("mtubes", "tcell", "hepa")


def check_csv(reference: str, candidate: str, prediction_columns: tuple[str, ...]) -> int:
    expected = csv.reader(io.StringIO(reference, newline=""), strict=True)
    actual = csv.reader(io.StringIO(candidate, newline=""), strict=True)
    identity_columns = ["guid", "sequence"]
    if next(expected, None) != identity_columns:
        raise ValueError("Reference header mismatch")
    header = [*identity_columns, *prediction_columns]
    if next(actual, None) != header:
        raise ValueError("Candidate header mismatch")

    expected_rows = list(expected)
    actual_rows = list(actual)
    if len(expected_rows) != len(actual_rows):
        raise ValueError("Row count mismatch")

    for line, (expected_row, actual_row) in enumerate(zip(expected_rows, actual_rows), start=2):
        if len(actual_row) != len(header):
            raise ValueError(f"Column count mismatch on row {line}")
        if actual_row[:len(identity_columns)] != expected_row:
            raise ValueError(f"GUID or sequence mismatch on row {line}")
        for column, raw_value in zip(prediction_columns, actual_row[len(identity_columns):]):
            try:
                value = float(raw_value)
            except ValueError as error:
                raise ValueError(f"Invalid value for {column} on row {line}") from error
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"Invalid value for {column} on row {line}")
    return len(actual_rows)


def run_csv_smoke_test() -> dict[str, object]:
    columns = tuple(f"rel_{cell}" for cell in FIXTURE_CELL_TYPES)
    header = "guid,sequence," + ",".join(columns) + "\n"
    reordered_header = "guid,sequence," + ",".join(reversed(columns)) + "\n"
    reference = "guid,sequence\nfixture-a,ACGT\nfixture-b,TGCA\n"
    first_row_tail = ",0.5" * (len(columns) - 1) + "\n"
    first_row = "fixture-a,ACGT,1" + first_row_tail
    second_row = "fixture-b,TGCA" + ",2" * len(columns) + "\n"
    rows = check_csv(reference, header + first_row + second_row, columns)
    invalid_cases = {
        "header": (reordered_header + first_row + second_row, "Candidate header"),
        "row_count": (header + first_row, "Row count"),
        "guid": (header + first_row + second_row.replace("fixture-b", "fixture-c"), "GUID or sequence"),
        "row_order": (header + second_row + first_row, "GUID or sequence"),
        "sequence": (header + first_row + second_row.replace("TGCA", "GGGG"), "GUID or sequence"),
        "column_count": (header + first_row.rstrip() + ",3\n" + second_row, "Column count"),
        **{
            name: (header + f"fixture-a,ACGT,{value}" + first_row_tail + second_row, "Invalid value")
            for name, value in (
                ("zero", "0"), ("negative", "-1"), ("nan", "NaN"), ("infinity", "inf"),
                ("blank", ""), ("text", "oops"),
            )
        },
    }
    for name, (candidate, expected_error) in invalid_cases.items():
        try:
            check_csv(reference, candidate, columns)
        except ValueError as error:
            if not str(error).startswith(expected_error):
                raise AssertionError(f"{name} failed for the wrong reason") from error
        else:
            raise AssertionError(f"{name} unexpectedly passed")
    return {
        "status": "passed",
        "valid_rows": rows,
        "rejected_cases": list(invalid_cases),
        "python": platform.python_version(),
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }


def summarize(input_path: Path, output_path: Path) -> dict[str, int | float]:
    with input_path.open(encoding="utf-8", newline="") as source:
        values = [float(row["value"]) for row in csv.DictReader(source)]

    result = {"rows": len(values), "mean": mean(values)}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, nargs="?", help="CSV with a numeric value column")
    parser.add_argument("output", type=Path, nargs="?", help="Path to the JSON result")
    parser.add_argument("--csv-smoke", type=Path, metavar="JSON", help="Run synthetic CSV checks")
    args = parser.parse_args()
    if args.csv_smoke is not None:
        if args.input is not None or args.output is not None:
            parser.error("--csv-smoke takes only the JSON output path")
        result = run_csv_smoke_test()
        args.csv_smoke.parent.mkdir(parents=True, exist_ok=True)
        args.csv_smoke.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(result))
        return
    if args.input is None or args.output is None:
        parser.error("pass input and output, or use --csv-smoke JSON")
    print(json.dumps(summarize(args.input, args.output)))


if __name__ == "__main__":
    main()
