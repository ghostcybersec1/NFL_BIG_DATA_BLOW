"""Prospect-level Combine features and rookie regular-season labels."""
from __future__ import annotations
import numpy as np
import pandas as pd
from .schema import TRACKING
from .preprocessing import clean_combine, clean_mirror_tracking, rookie_pass_block_labels


def build_features(frames: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Use only Combine inputs; aggregate regular-season pass blocks as the label."""
    ol = frames["players"][frames["players"].nfl_position.isin(["C", "G", "T"])].copy()
    if not ol.draft_year.isin([2023, 2024, 2025]).all():
        raise ValueError("Unexpected draft cohort")
    ol["split"] = np.where(ol.draft_year.eq(2025), "holdout", "development")
    combine, cleaning = clean_combine(frames["combine"])
    mirror, mirror_log = clean_mirror_tracking(frames["tracking"], ol.nfl_id)
    cleaning.append(mirror_log)
    event = mirror.groupby(["nfl_id", "event_id"], as_index=False).agg(
        mirror_p90_speed=("s", lambda x: x.quantile(.9)),
        mirror_stop_fraction=("s", lambda x: (x <= 1).mean()), frames=("s", "size"))
    event = event[event.frames.ge(20)]
    drill = event.groupby("nfl_id", as_index=False)[TRACKING].median()
    labels = rookie_pass_block_labels(frames["plays"], frames["games"], ol)
    table = ol.merge(combine, on="nfl_id", how="left", validate="one_to_one")
    table = table.merge(drill, on="nfl_id", how="left", validate="one_to_one")
    table = table.merge(labels, on="nfl_id", how="left", validate="one_to_one")
    table["position_G"] = table.nfl_position.eq("G").astype(int)
    table["position_T"] = table.nfl_position.eq("T").astype(int)
    if not table.nfl_id.is_unique or table.loc[table.pass_block_snaps.ge(50), "pressure_rate"].isna().any():
        raise ValueError("Invalid player-level feature table")
    return table, ol[["nfl_id", "draft_year", "nfl_position", "split"]], pd.DataFrame(cleaning)
