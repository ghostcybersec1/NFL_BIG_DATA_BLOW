"""Reproduce the published pass-rush distance audit from competition CSVs.

The returned artifact contains cohort aggregates only. Individual drill and
game rows stay in memory and are never written to the service artifact.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


YEARS = (2023, 2024, 2025)
SOURCE_FILES = ("players.csv", "games.csv", "player_play.csv", "combine_tracking.csv") + tuple(
    f"game_tracking_{year}.csv" for year in YEARS
)
METRICS = {
    "reported_dis_sum": "Reported dis sum",
    "reconstructed_path_yards": "Reconstructed path",
    "p90_speed_yps": "Recorded p90 speed",
}


def _check_steps(frame: pd.DataFrame, keys: list[str], source: str, year: int) -> dict:
    frame = frame.dropna(subset=keys + ["time", "x", "y", "s", "dis"]).copy()
    frame["timestamp"] = pd.to_datetime(frame.time, format="ISO8601", utc=True, errors="coerce")
    if frame.timestamp.isna().any():
        raise ValueError(f"{source} {year} contains unparseable tracking times")
    frame = frame.sort_values(keys + ["timestamp"])
    grouped = frame.groupby(keys, sort=False)
    frame["dt"] = grouped.timestamp.diff().dt.total_seconds()
    frame["step"] = np.hypot(grouped.x.diff(), grouped.y.diff())
    moving = frame.dt.between(.08, .12) & frame.step.between(.1, .8) & frame.s.gt(1)
    z = frame.loc[moving, ["step", "s", "dt", "dis"]]
    if len(z) <= 10_000:
        raise ValueError(f"Too few moving {source} {year} frames to audit")
    return {
        "source": source,
        "year": year,
        "frames": len(z),
        "step_over_speed_time": float((z.step / (z.s * z.dt)).median()),
        "dis_over_step": float((z.dis / z.step).median()),
        "dis_over_step_squared": float((z.dis / z.step.pow(2)).median()),
    }


def _adjusted_association(frame: pd.DataFrame, feature: str, repeats: int) -> dict:
    z = frame.dropna(subset=[feature, "median_getoff_seconds"]).copy()
    dummy = pd.get_dummies(z[["draft_year", "nfl_position"]].astype(str),
                           drop_first=True, dtype=float)
    scaled = (z[feature] - z[feature].mean()) / z[feature].std()
    x = np.column_stack([np.ones(len(z)), scaled.to_numpy(), dummy.to_numpy()])
    y = z.median_getoff_seconds.to_numpy()
    weight = np.sqrt(z.getoff_plays.to_numpy() / z.getoff_plays.mean())

    def fit(xx: np.ndarray, yy: np.ndarray, ww: np.ndarray) -> float:
        return float(np.linalg.lstsq(xx * ww[:, None], yy * ww, rcond=None)[0][1])

    estimate = fit(x, y, weight)
    rng = np.random.default_rng(2027)
    bootstrap = []
    for _ in range(repeats):
        idx = rng.integers(0, len(z), len(z))
        bootstrap.append(fit(x[idx], y[idx], weight[idx]))
    return {
        "feature": feature,
        "players": len(z),
        "seconds_per_1sd": estimate,
        "ci_low": float(np.quantile(bootstrap, .025)),
        "ci_high": float(np.quantile(bootstrap, .975)),
    }


def build_distance_study(data_dir: Path, *, game_rows: int = 500_000,
                         correlation_repeats: int = 2000,
                         adjusted_repeats: int = 3000) -> dict:
    """Return the notebook's aggregate field, rank, and NFL get-off results."""
    data_dir = Path(data_dir)
    for name in SOURCE_FILES:
        if not (data_dir / name).is_file():
            raise FileNotFoundError(data_dir / name)
    combine = pd.read_csv(data_dir / "combine_tracking.csv", usecols=[
        "draft_year", "event_id", "nfl_id", "entity_type", "drill_name",
        "time", "x", "y", "s", "dis"])
    combine = combine[combine.entity_type.eq("PLAYER")].copy()
    if combine.duplicated(["event_id", "nfl_id", "time"]).any():
        raise ValueError("Duplicate Combine player tracking keys")

    checks = [_check_steps(combine[combine.draft_year.eq(year)],
                           ["event_id", "nfl_id"], "Combine", year) for year in YEARS]
    for year in YEARS:
        game = pd.read_csv(data_dir / f"game_tracking_{year}.csv", usecols=[
            "game_id", "play_id", "nfl_id", "time", "x", "y", "s", "dis"],
            nrows=game_rows)
        checks.append(_check_steps(game, ["game_id", "play_id", "nfl_id"], "Game", year))
        del game
    for row in checks:
        if not .9 <= row["step_over_speed_time"] <= 1.1:
            raise ValueError("Coordinate movement disagrees with recorded speed")
        ratio = row["dis_over_step_squared"] if row["source"] == "Combine" else row["dis_over_step"]
        if not .8 <= ratio <= 1.2:
            raise ValueError(f"Unexpected {row['source']} dis encoding")

    players = pd.read_csv(data_dir / "players.csv", usecols=[
        "nfl_id", "draft_year", "nfl_position"])
    if not players.nfl_id.is_unique:
        raise ValueError("Duplicate player IDs")
    rush = combine[combine.drill_name.eq("PASS_RUSH_DRILL")].copy()
    rush["timestamp"] = pd.to_datetime(rush.time, format="ISO8601", utc=True)
    rush = rush.sort_values(["nfl_id", "event_id", "timestamp"])
    grouped = rush.groupby(["nfl_id", "event_id"], sort=False)
    rush["step"] = np.hypot(grouped.x.diff(), grouped.y.diff())
    attempts = rush[rush.step.notna()].groupby(["nfl_id", "event_id"], as_index=False).agg(
        reported_dis_sum=("dis", "sum"),
        reconstructed_path_yards=("step", "sum"),
        frames=("step", "size"),
        p90_speed_yps=("s", lambda x: x.quantile(.9)),
    )
    if attempts.empty or not attempts.frames.ge(30).all():
        raise ValueError("Pass-rush attempts have insufficient tracking coverage")
    drill = attempts.groupby("nfl_id", as_index=False)[list(METRICS)].median()
    drill = drill.merge(players, on="nfl_id", validate="one_to_one")
    rank_records = []
    for year, group in drill.groupby("draft_year"):
        idx = group.index
        drill.loc[idx, "reported_rank"] = group.reported_dis_sum.rank()
        drill.loc[idx, "path_rank"] = group.reconstructed_path_yards.rank()
        shift = (drill.loc[idx, "reported_rank"] - drill.loc[idx, "path_rank"]).abs()
        rank_records.append({
            "year": int(year), "players": len(group),
            "rank_rho": float(spearmanr(group.reported_dis_sum,
                                        group.reconstructed_path_yards).statistic),
            "median_rank_shift": float(shift.median()),
            "players_shifting_10_plus": int(shift.ge(10).sum()),
            "reported_dis_vs_speed_rho": float(spearmanr(group.reported_dis_sum,
                                                          group.p90_speed_yps).statistic),
        })

    games = pd.read_csv(data_dir / "games.csv", usecols=["game_id", "season", "season_type"])
    plays = pd.read_csv(data_dir / "player_play.csv", usecols=[
        "game_id", "play_id", "nfl_id", "player_get_off", "play_nullified_by_penalty"],
        low_memory=False)
    if not games.game_id.is_unique or plays.duplicated(["game_id", "play_id", "nfl_id"]).any():
        raise ValueError("Duplicate game or player-play keys")
    rookie = plays.merge(games, on="game_id", validate="many_to_one").merge(
        players, on="nfl_id", validate="many_to_one")
    rookie = rookie[
        rookie.season.eq(rookie.draft_year) & rookie.season_type.eq("REG") &
        rookie.play_nullified_by_penalty.eq("N") & rookie.player_get_off.notna() &
        rookie.nfl_position.isin(["DE", "DT", "NT", "OLB"])
    ]
    game_player = rookie.groupby(["draft_year", "nfl_id", "nfl_position"], as_index=False).agg(
        getoff_plays=("player_get_off", "size"),
        median_getoff_seconds=("player_get_off", "median"),
    )
    game_player = game_player[game_player.getoff_plays.ge(50)]
    linked = game_player.merge(drill, on=["draft_year", "nfl_id", "nfl_position"],
                               validate="one_to_one")
    if len(linked) != len(game_player):
        raise ValueError("Eligible rookie get-off players lack pass-rush drill tracking")

    rng = np.random.default_rng(2027)
    correlations = []
    for year, group in linked.groupby("draft_year"):
        target = group.median_getoff_seconds.to_numpy()
        for column, name in METRICS.items():
            values = group[column].to_numpy()
            bootstrap = []
            for _ in range(correlation_repeats):
                idx = rng.integers(0, len(group), len(group))
                result = spearmanr(values[idx], target[idx]).statistic
                if np.isfinite(result):
                    bootstrap.append(result)
            correlations.append({
                "year": int(year), "metric": name, "players": len(group),
                "spearman_rho": float(spearmanr(values, target).statistic),
                "ci_low": float(np.quantile(bootstrap, .025)),
                "ci_high": float(np.quantile(bootstrap, .975)),
            })
    adjusted = [_adjusted_association(linked, column, adjusted_repeats)
                for column in METRICS]
    return {
        "schema_version": 1,
        "title": "When distance is not distance",
        "population": "2023–2025 Combine PASS_RUSH_DRILL; rookie REG DE/DT/NT/OLB with >=50 get-off plays",
        "field_checks": checks,
        "rank_changes": rank_records,
        "getoff_correlations": correlations,
        "position_adjusted": adjusted,
        "source_file_bytes": {name: (data_dir / name).stat().st_size for name in SOURCE_FILES},
        "outcome_status": "exploratory_2025_previously_examined",
        "scouting_decision": "Reconstruct Combine path from x/y and keep speed separate; do not rank prospects by summed Combine dis.",
        "limitation": "Position-and-cohort-adjusted intervals include zero; no individual prospect forecast is validated.",
        "notebook_url": "https://www.kaggle.com/code/alberttableau/nfl-2027-pass-rush-distance-audit",
    }
