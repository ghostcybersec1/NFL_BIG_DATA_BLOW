"""Player-level CV, locked cohort evaluation, and release decision."""
from __future__ import annotations
import hashlib
import json
import numpy as np
import pandas as pd
import mlflow
from scipy.special import xlogy
from sklearn.model_selection import StratifiedKFold
from feature_pipeline.schema import POSITION, TRADITIONAL, TRACKING
from .train import fit_model
from .tune import tune_xgb


def score(frame: pd.DataFrame, prediction: np.ndarray) -> dict[str, float]:
    prediction = np.clip(np.asarray(prediction), .001, .999)
    y = frame.pressure_rate.to_numpy()
    n = frame.pass_block_snaps.to_numpy()
    c = frame.pressures.to_numpy()
    return {"player_mae": float(np.mean(np.abs(y-prediction))),
            "snap_weighted_mae": float(np.average(np.abs(y-prediction), weights=n)),
            "binomial_log_loss": float(-np.sum(xlogy(c, prediction)+xlogy(n-c, 1-prediction))/n.sum())}


def position_rates(frame: pd.DataFrame) -> dict[str, float]:
    return {str(pos): float(group.pressures.sum()/group.pass_block_snaps.sum())
            for pos, group in frame.groupby("nfl_position")}


def position_predict(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    rates = position_rates(train)
    default = float(train.pressures.sum()/train.pass_block_snaps.sum())
    return test.nfl_position.map(rates).fillna(default).to_numpy()


def evaluate(table: pd.DataFrame, tracking_uri: str, fingerprints: dict[str, str], trials: int = 12) -> dict:
    eligible = table[table.pass_block_snaps.ge(50)].copy()
    dev = eligible[eligible.split.eq("development")].reset_index(drop=True)
    hold = eligible[eligible.split.eq("holdout")].reset_index(drop=True)
    if len(dev) < 30 or len(hold) < 15:
        raise ValueError("Insufficient independent players for this cohort protocol")
    sets = {"traditional": POSITION+TRADITIONAL, "tracking": POSITION+TRACKING,
            "combined": POSITION+TRADITIONAL+TRACKING}
    folds = list(StratifiedKFold(n_splits=3, shuffle=True, random_state=2027).split(dev, dev.draft_year))
    def oof(family: str, features: str, params: dict | None = None) -> np.ndarray:
        pred = np.full(len(dev), np.nan)
        for train_idx, val_idx in folds:
            tr, val = dev.iloc[train_idx], dev.iloc[val_idx]
            if family == "position_mean":
                pred[val_idx] = position_predict(tr, val)
            else:
                fitted = fit_model(family, sets[features], tr, params)
                pred[val_idx] = fitted.predict(val[sets[features]])
        return np.clip(pred, .001, .999)
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("nfl2027_ol_pipeline")
    specs = [("position_mean", "traditional"), ("ridge", "traditional"),
             ("ridge", "tracking"), ("ridge", "combined"), ("xgb", "combined")]
    cv = []
    for family, features in specs:
        metrics = score(dev, oof(family, features))
        cv.append(dict(model=family, features=features, **metrics))
        with mlflow.start_run(run_name=f"cv_{family}_{features}"):
            mlflow.log_params({"family": family, "features": features, "min_snaps": 50,
                               "source_manifest_sha256": hashlib.sha256(json.dumps(fingerprints, sort_keys=True).encode()).hexdigest()})
            mlflow.log_metrics({"cv_"+k: v for k, v in metrics.items()})
    best_params, best_value = tune_xgb(
        lambda params: score(dev, oof("xgb", "combined", params))["player_mae"], trials=trials)
    cv.append(dict(model="xgb_tuned", features="combined",
                   **score(dev, oof("xgb", "combined", best_params))))
    cv.sort(key=lambda x: x["player_mae"])
    winner = cv[0]
    def trained(family: str, features: str, params: dict | None = None) -> np.ndarray:
        if family == "position_mean":
            return position_predict(dev, hold)
        m = fit_model(family, sets[features], dev, params)
        return np.clip(m.predict(hold[sets[features]]), .001, .999)
    selected = trained("xgb" if winner["model"] == "xgb_tuned" else winner["model"],
                       winner["features"], best_params if winner["model"] == "xgb_tuned" else None)
    baseline = trained("position_mean", "traditional")
    traditional = trained("ridge", "traditional")
    combined = trained("ridge", "combined")
    y = hold.pressure_rate.to_numpy()
    delta = np.abs(y-combined)-np.abs(y-traditional)
    select_delta = np.abs(y-selected)-np.abs(y-baseline)
    rng = np.random.default_rng(2027)
    def ci(values):
        idx = rng.integers(0, len(values), size=(5000, len(values)))
        return np.quantile(values[idx].mean(axis=1), [.025, .975]).tolist()
    report = {
        "development_players": len(dev), "holdout_players": len(hold),
        "cv": cv, "selected_model": winner["model"],
        "optuna_best_cv_player_mae": best_value,
        "holdout_selected": score(hold, selected),
        "holdout_position": score(hold, baseline),
        "holdout_traditional": score(hold, traditional),
        "holdout_combined": score(hold, combined),
        "combined_minus_traditional_mae_ci95": ci(delta),
        "selected_minus_position_mae_ci95": ci(select_delta),
    }
    report["release_decision"] = ("tracking_candidate" if report["combined_minus_traditional_mae_ci95"][1] < 0
                                  and report["selected_minus_position_mae_ci95"][1] < 0
                                  else "reference_and_diagnostics_only")
    with mlflow.start_run(run_name="locked_2025_holdout"):
        mlflow.log_params({"selected_model": winner["model"], "release_decision": report["release_decision"]})
        mlflow.log_metrics({"holdout_"+k: v for k, v in report["holdout_selected"].items()})
    return report
