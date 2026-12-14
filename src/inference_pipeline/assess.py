"""Low latency, read-only inference over a validated aggregate reference artifact."""
from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np


@lru_cache(maxsize=1)
def load_reference() -> dict:
    path = Path(os.environ.get("NFL_REFERENCE_ARTIFACT", "artifacts/ol_reference.json"))
    artifact = json.loads(path.read_text())
    if artifact.get("schema_version") != 1 or set(artifact.get("positions", {})) != {"C", "G", "T"}:
        raise ValueError(f"Invalid reference artifact: {path}")
    return artifact


def assess(position: str, frames: list[dict], artifact: dict | None = None) -> dict:
    """Summarize a 10 Hz mirror drill and compare it with positional references.

    The outcome rate is an aggregate position reference, not an individual prediction.
    """
    artifact = artifact or load_reference()
    if position not in artifact["positions"]:
        raise ValueError("position must be C, G, or T")
    if not 20 <= len(frames) <= 500:
        raise ValueError("20 to 500 tracking frames are required")
    times = np.array([f["time_ms"] for f in frames], dtype=float)
    speeds = np.array([f["speed"] for f in frames], dtype=float)
    if not np.isfinite(times).all() or not np.isfinite(speeds).all():
        raise ValueError("time_ms and speed must be finite")
    if (speeds < 0).any() or (speeds > 30).any():
        raise ValueError("speed must be between 0 and 30 in the Combine source unit")
    dt = np.diff(times)
    if (dt <= 0).any():
        raise ValueError("time_ms must be strictly increasing")
    median_dt = float(np.median(dt))
    if not 80 <= median_dt <= 120:
        raise ValueError("median frame interval must be approximately 100 ms")
    if (dt > 250).mean() > .05:
        raise ValueError("too many gaps in the 10 Hz tracking sequence")
    p90 = float(np.quantile(speeds, .9))
    stop = float((speeds <= 1).mean())
    ref = artifact["positions"][position]
    def percentile(value: float, name: str) -> float:
        quantiles = np.asarray(ref[name], dtype=float)
        if len(quantiles) != 5 or not np.isfinite(quantiles).all():
            raise ValueError("empty drill reference distribution")
        return float(np.interp(value, quantiles, [5, 25, 50, 75, 95]))
    return {
        "position": position,
        "drill": {
            "frames": len(frames), "duration_seconds": float((times[-1]-times[0])/1000),
            "p90_speed_source_unit": p90, "approx_p90_speed_percentile": percentile(p90, "mirror_speed_quantiles"),
            "stop_fraction": stop, "approx_stop_fraction_percentile": percentile(stop, "mirror_stop_quantiles"),
        },
        "position_reference": {
            "rookie_pressure_rate": ref["reference_pressure_rate"],
            "ci95_population_rate": ref["reference_ci95_player_bootstrap"],
            "historical_players": ref["rookies_with_50_snaps"],
        },
        "interpretation": artifact["limitation"],
        "service_mode": artifact["service_mode"],
    }
