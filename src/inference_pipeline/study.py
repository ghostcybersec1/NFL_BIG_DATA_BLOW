"""Read the aggregate distance study without loading player-level competition data."""
from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=1)
def load_distance_study() -> dict:
    path = Path(os.environ.get("NFL_DISTANCE_STUDY_ARTIFACT", "artifacts/distance_study.json"))
    study = json.loads(path.read_text())
    if (study.get("schema_version") != 1 or
            [row.get("year") for row in study.get("rank_changes", [])] != [2023, 2024, 2025] or
            len(study.get("field_checks", [])) != 6 or
            len(study.get("getoff_correlations", [])) != 9):
        raise ValueError(f"Invalid distance study artifact: {path}")
    return study
