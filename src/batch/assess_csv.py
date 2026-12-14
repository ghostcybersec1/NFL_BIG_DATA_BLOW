"""Batch inference for user-supplied mirror drills, using the same service contract.

Input CSV: prospect_id,position,time_ms,speed; one row per 10 Hz frame.
Output JSON contains descriptive drill summaries and position references only.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from inference_pipeline.assess import assess


def run(input_csv: Path, output_json: Path) -> list[dict]:
    frame = pd.read_csv(input_csv)
    required = ["prospect_id", "position", "time_ms", "speed"]
    if list(frame.columns) != required:
        raise ValueError(f"CSV columns must be exactly {required}")
    results = []
    for (prospect_id, position), group in frame.groupby(["prospect_id", "position"], sort=True):
        summary = assess(str(position), group[["time_ms", "speed"]].to_dict(orient="records"))
        results.append({"prospect_id": str(prospect_id), **summary})
    if not results:
        raise ValueError("No prospect drills in CSV")
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(results, indent=2, allow_nan=False))
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_csv", type=Path)
    parser.add_argument("output_json", type=Path)
    args = parser.parse_args()
    print(f"Assessed {len(run(args.input_csv, args.output_json))} drills")


if __name__ == "__main__":
    main()
