"""Source ingestion and immutable input fingerprints."""
from __future__ import annotations
import hashlib
from pathlib import Path
import pandas as pd
from .schema import REQUIRED, TRADITIONAL


def resolve_data_dir(data_dir: Path) -> Path:
    """Find the one CSV directory in either flat or nested Kaggle extraction layouts."""
    data_dir = data_dir.resolve()
    if all((data_dir / name).is_file() for name in REQUIRED):
        return data_dir
    candidates = {path.parent for path in data_dir.rglob("players.csv")
                  if all((path.parent / name).is_file() for name in REQUIRED)}
    if len(candidates) != 1:
        raise FileNotFoundError(
            f"Expected one directory containing {REQUIRED} below {data_dir}; found {len(candidates)}")
    return candidates.pop()


def source_manifest(data_dir: Path) -> dict[str, str]:
    """Fail on missing inputs and fingerprint exact source bytes."""
    result = {}
    for name in REQUIRED:
        path = data_dir / name
        if not path.is_file():
            raise FileNotFoundError(f"Required Kaggle CSV is missing: {path}")
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
                digest.update(block)
        result[name] = digest.hexdigest()
    return result


def load_sources(data_dir: Path) -> dict[str, pd.DataFrame]:
    players = pd.read_csv(data_dir / "players.csv", usecols=["nfl_id", "draft_year", "nfl_position"])
    games = pd.read_csv(data_dir / "games.csv", usecols=["game_id", "season", "season_type"])
    plays = pd.read_csv(data_dir / "player_play.csv", usecols=[
        "game_id", "play_id", "nfl_id", "pressure_allowed", "sack_allowed"], low_memory=False)
    combine = pd.read_csv(data_dir / "combine_results.csv", usecols=["nfl_id"] + TRADITIONAL)
    tracking = pd.read_csv(data_dir / "combine_tracking.csv", usecols=[
        "event_id", "nfl_id", "entity_type", "time", "drill_name", "s"])
    return dict(players=players, games=games, plays=plays, combine=combine, tracking=tracking)
