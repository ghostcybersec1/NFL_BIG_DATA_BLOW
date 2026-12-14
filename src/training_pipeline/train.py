"""Small-sample model factories and releasable position references."""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor


def model(family: str, params: dict | None = None):
    if family == "ridge":
        return make_pipeline(SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
                             StandardScaler(), Ridge(alpha=20.0))
    options = dict(n_estimators=100, max_depth=1, learning_rate=.04, min_child_weight=4,
                   reg_lambda=20.0, objective="reg:squarederror", tree_method="hist",
                   n_jobs=1, random_state=2027)
    options.update(params or {})
    return make_pipeline(SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
                         XGBRegressor(**options))


def fit_model(family: str, columns: list[str], train: pd.DataFrame, params: dict | None = None):
    """Fit an imputer and estimator on a training fold only."""
    return model(family, params).fit(train[columns], train.pressure_rate)


def reference_artifact(table: pd.DataFrame, report: dict, fingerprints: dict) -> dict:
    """Refit aggregate reference on all cohorts after locked evaluation."""
    eligible = table[table.pass_block_snaps.ge(50)]
    rng = np.random.default_rng(2027)
    by_position = {}
    for pos, group in eligible.groupby("nfl_position"):
        counts = group[["pressures", "pass_block_snaps"]].to_numpy()
        idx = rng.integers(0, len(group), size=(5000, len(group)))
        sampled = counts[idx]
        boot = sampled[:, :, 0].sum(axis=1) / sampled[:, :, 1].sum(axis=1)
        drill = table[table.nfl_position.eq(pos)]
        speed_quantiles = drill.mirror_p90_speed.dropna().quantile([.05, .25, .5, .75, .95]).tolist()
        stop_quantiles = drill.mirror_stop_fraction.dropna().quantile([.05, .25, .5, .75, .95]).tolist()
        by_position[str(pos)] = {
            "reference_pressure_rate": float(counts[:, 0].sum()/counts[:, 1].sum()),
            "reference_ci95_player_bootstrap": np.quantile(boot, [.025, .975]).tolist(),
            "rookies_with_50_snaps": len(group),
            "mirror_speed_quantiles": [float(x) for x in speed_quantiles],
            "mirror_stop_quantiles": [float(x) for x in stop_quantiles],
        }
    return {
        "schema_version": 1,
        "service_mode": "reference_and_diagnostics_only" if report["release_decision"] != "tracking_candidate"
                        else "tracking_candidate_pending_review",
        "source_sha256": fingerprints,
        "population": "2023-2025 C/G/T, rookie REG, >=50 recorded pass-block opportunities",
        "holdout_evaluation": report,
        "positions": by_position,
        "limitation": "Position reference is an aggregate benchmark; mirror percentiles are descriptive and have no validated individual risk interpretation.",
    }
