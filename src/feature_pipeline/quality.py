"""Great Expectations gates for raw and cleaned data."""
from __future__ import annotations
import pandas as pd
import great_expectations as gx
import great_expectations.expectations as gxe


def quality_gate(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Great Expectations checks plus cross-table key checks; fail closed."""
    ctx = gx.get_context(mode="ephemeral")
    ds = ctx.data_sources.add_pandas(name="ol_pipeline")
    rows = []
    expected = {
        "players": [gxe.ExpectColumnValuesToBeUnique(column="nfl_id"),
                    gxe.ExpectColumnValuesToNotBeNull(column="nfl_id")],
        "games": [gxe.ExpectColumnValuesToBeUnique(column="game_id")],
        "plays": [gxe.ExpectCompoundColumnsToBeUnique(column_list=["game_id", "play_id", "nfl_id"]),
                  gxe.ExpectColumnValuesToBeInSet(column="pressure_allowed", value_set=[True, False]),
                  gxe.ExpectColumnValuesToBeBetween(column="sack_allowed", min_value=0, max_value=1)],
        "combine": [gxe.ExpectColumnValuesToBeUnique(column="nfl_id")],
    }
    for name, checks in expected.items():
        asset = ds.add_dataframe_asset(name=name)
        batch = asset.add_batch_definition_whole_dataframe("all").get_batch(
            batch_parameters={"dataframe": frames[name]})
        for check in checks:
            rows.append({"table": name, "check": type(check).__name__,
                         "passed": bool(batch.validate(check).success)})
    p, g, pp, c = (frames[x] for x in ["players", "games", "plays", "combine"])
    for name, bad in [
        ("plays.player_fk", (~pp.nfl_id.isin(p.nfl_id)).sum()),
        ("plays.game_fk", (~pp.game_id.isin(g.game_id)).sum()),
        ("combine.player_fk", (~c.nfl_id.isin(p.nfl_id)).sum()),
    ]:
        rows.append({"table": name, "check": "ForeignKey", "passed": int(bad) == 0})
    report = pd.DataFrame(rows)
    if not report.passed.all():
        raise ValueError(f"Source quality failed: {report.loc[~report.passed].to_dict('records')}")
    return report


def clean_quality_gate(table: pd.DataFrame) -> pd.DataFrame:
    eligible = table[table.pass_block_snaps.ge(50)]
    ctx = gx.get_context(mode="ephemeral")
    ds = ctx.data_sources.add_pandas(name="ol_clean_pipeline")
    batch = ds.add_dataframe_asset(name="eligible").add_batch_definition_whole_dataframe("all").get_batch(
        batch_parameters={"dataframe": eligible})
    checks = [gxe.ExpectColumnValuesToBeUnique(column="nfl_id"),
              gxe.ExpectColumnValuesToBeBetween(column="pass_block_snaps", min_value=50),
              gxe.ExpectColumnValuesToBeBetween(column="pressure_rate", min_value=0, max_value=1),
              gxe.ExpectColumnValuesToBeInSet(column="split", value_set=["development", "holdout"]),
              gxe.ExpectColumnValuesToBeBetween(column="mirror_p90_speed", min_value=0, max_value=30),
              gxe.ExpectColumnValuesToBeBetween(column="mirror_stop_fraction", min_value=0, max_value=1)]
    report = pd.DataFrame([{"check": type(check).__name__, "column": getattr(check, "column", None),
                            "passed": bool(batch.validate(check).success)} for check in checks])
    if not report.passed.all():
        raise ValueError(f"Clean feature quality failed: {report.loc[~report.passed].to_dict('records')}")
    return report
