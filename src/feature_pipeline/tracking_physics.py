"""Validate one 10 Hz trajectory against the coordinates and reported distance."""
from __future__ import annotations

import numpy as np


def audit_distance(frames: list[dict]) -> dict:
    """Classify the observed meaning of ``dis`` without assuming a source file.

    The returned path uses x/y differences. Encoding checks use moving frames
    only, because rounding and sensor jitter dominate at near-zero displacement.
    """
    if not 20 <= len(frames) <= 500:
        raise ValueError("20 to 500 tracking frames are required")
    values = np.asarray([[frame[name] for name in ("time_ms", "x", "y", "speed", "dis")]
                         for frame in frames], dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("tracking values must be finite")
    time_ms, x, y, speed, reported = values.T
    if (speed < 0).any() or (speed > 30).any() or (reported < 0).any():
        raise ValueError("speed must be 0–30 yd/s and dis must be nonnegative")
    dt_ms = np.diff(time_ms)
    if (dt_ms <= 0).any():
        raise ValueError("time_ms must be strictly increasing")
    if not 80 <= float(np.median(dt_ms)) <= 120:
        raise ValueError("median frame interval must be approximately 100 ms")
    if float((dt_ms > 250).mean()) > .05:
        raise ValueError("too many gaps in the 10 Hz tracking sequence")

    step = np.hypot(np.diff(x), np.diff(y))
    moving = ((dt_ms >= 80) & (dt_ms <= 120) & (step >= .1) & (step <= .8)
              & (speed[1:] > 1))
    if int(moving.sum()) < 10:
        raise ValueError("at least ten moving frames are required to identify dis encoding")
    measured_step = step[moving]
    measured_dis = reported[1:][moving]
    linear_error = float(np.median(np.abs(measured_dis - measured_step) / measured_step))
    squared_error = float(np.median(np.abs(measured_dis - measured_step**2)
                                    / measured_step**2))
    if squared_error < .2 and squared_error * 1.5 < linear_error:
        encoding = "squared_step"
        interpretation = ("Reported dis behaves like squared frame displacement. "
                          "Use the x/y path for distance; keep speed as a separate measure.")
    elif linear_error < .1 and linear_error * 1.5 < squared_error:
        encoding = "distance"
        interpretation = "Reported dis agrees with coordinate distance on moving frames."
    else:
        encoding = "undetermined"
        interpretation = "This track does not establish how dis is encoded; inspect the source."
    return {
        "frames": len(frames),
        "moving_frames_checked": int(moving.sum()),
        "coordinate_path_yards": float(step.sum()),
        "reported_dis_sum": float(reported[1:].sum()),
        "median_step_over_speed_time": float(np.median(
            measured_step / (speed[1:][moving] * dt_ms[moving] / 1000))),
        "median_dis_over_step": float(np.median(measured_dis / measured_step)),
        "median_dis_over_step_squared": float(np.median(measured_dis / measured_step**2)),
        "observed_dis_encoding": encoding,
        "interpretation": interpretation,
    }
