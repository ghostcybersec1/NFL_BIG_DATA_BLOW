"""Deterministic source cleaning and rookie opportunity selection."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .schema import TRACKING


BOUNDS = [
    ("combine_height", 60, 90), ("combine_weight", 150, 450),
    ("arm_length", 20, 45), ("ten_yd_split", 1, 3),
    ("forty", 3, 8), ("short_shuttle", 3, 8),
]


def clean_combine(frame: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    combine = frame.copy()
    cleaning = []
    for col, lo, hi in BOUNDS:
        before = combine[col].copy()
        combine[col] = pd.to_numeric(combine[col], errors="coerce")
        parse_failures = int(before.notna().sum() - combine[col].notna().sum())
        invalid = combine[col].notna() & ~combine[col].between(lo, hi)
        combine.loc[invalid, col] = np.nan
        cleaning.append({"column": col, "parse_failures": parse_failures,
                         "out_of_range_to_null": int(invalid.sum()),
                         "remaining_missing": int(combine[col].isna().sum())})
    return combine, cleaning


def clean_mirror_tracking(tracking: pd.DataFrame, ol_ids: pd.Series) -> tuple[pd.DataFrame, dict]:
    mirror = tracking[tracking.entity_type.eq("PLAYER") & tracking.drill_name.isin(
        ["PASS_PRO-MIRROR_DRILL", "PASS_PRO_MIRROR_DRILL"]) & tracking.nfl_id.isin(ol_ids)].copy()
    if mirror.empty or mirror.duplicated(["event_id", "nfl_id", "time"]).any():
        raise ValueError("Mirror tracking missing or duplicate frame keys")
    if mirror.s.notna().any() and not mirror.s.dropna().between(0, 30).all():
        raise ValueError("Mirror speed outside expected source range")
    mirror["timestamp"] = pd.to_datetime(mirror.time, errors="coerce", utc=True)
    log = {"column": "mirror_timestamp", "parse_failures": int(mirror.timestamp.isna().sum()),
           "out_of_range_to_null": 0, "remaining_missing": 0}
    return mirror.dropna(subset=["timestamp", "s"]), log


def rookie_pass_block_labels(plays: pd.DataFrame, games: pd.DataFrame, ol: pd.DataFrame) -> pd.DataFrame:
    pp = plays.merge(games, on="game_id", validate="many_to_one")
    pp = pp.merge(ol, on="nfl_id", validate="many_to_one")
    pp = pp[pp.season.eq(pp.draft_year) & pp.season_type.eq("REG") & pp.pressure_allowed.notna()].copy()
    if not pp.pressure_allowed.isin([True, False]).all():
        raise ValueError("Unexpected pressure_allowed label")
    pp["pressure"] = pp.pressure_allowed.astype(int)
    labels = pp.groupby("nfl_id", as_index=False).agg(
        pass_block_snaps=("pressure", "size"), pressures=("pressure", "sum"))
    labels["pressure_rate"] = labels.pressures / labels.pass_block_snaps
    return labels
