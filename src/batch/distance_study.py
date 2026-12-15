"""Build the aggregate pass-rush distance study used by the API and dashboard."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from feature_pipeline.distance_study import build_distance_study
from feature_pipeline.load import resolve_data_dir


def run(data_dir: Path, output: Path) -> dict:
    study = build_distance_study(resolve_data_dir(data_dir))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(study, indent=2, allow_nan=False) + "\n")
    return study


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/distance_study.json"))
    args = parser.parse_args()
    result = run(args.data_dir, args.output)
    print(json.dumps({"artifact": str(args.output),
                      "cohorts": [row["year"] for row in result["rank_changes"]],
                      "getoff_players": sum(row["players"] for row in result["getoff_correlations"]
                                            if row["metric"] == "Reported dis sum")}, indent=2))


if __name__ == "__main__":
    main()
