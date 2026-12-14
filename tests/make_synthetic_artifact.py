"""Create an explicitly synthetic artifact for CI image smoke tests only."""
import json
from pathlib import Path

artifact = {
    "schema_version": 1,
    "service_mode": "reference_and_diagnostics_only",
    "source_sha256": {"synthetic_ci_fixture": "true"},
    "population": "SYNTHETIC CI FIXTURE — NO NFL DATA",
    "holdout_evaluation": {"synthetic": True},
    "limitation": "Synthetic CI fixture; no football interpretation.",
    "positions": {pos: {
        "reference_pressure_rate": .1,
        "reference_ci95_player_bootstrap": [.08, .12],
        "rookies_with_50_snaps": 10,
        "mirror_speed_quantiles": [1, 2, 3, 4, 5],
        "mirror_stop_quantiles": [0, .1, .2, .3, .4],
    } for pos in ["C", "G", "T"]},
}
path = Path("artifacts/ol_reference.json")
path.parent.mkdir(parents=True, exist_ok=True)
path.write_text(json.dumps(artifact))
print(path)
