"""Development-only Optuna search for a deliberately small XGBoost model."""
from __future__ import annotations

from collections.abc import Callable

import mlflow
import optuna


def tune_xgb(objective_score: Callable[[dict], float], trials: int = 12) -> tuple[dict, float]:
    if trials < 1:
        raise ValueError("At least one Optuna trial is required")
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=2027))

    def objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 50, 150, step=25),
            "max_depth": trial.suggest_int("max_depth", 1, 2),
            "learning_rate": trial.suggest_float("learning_rate", .02, .1, log=True),
            "min_child_weight": trial.suggest_int("min_child_weight", 3, 10),
            "reg_lambda": trial.suggest_float("reg_lambda", 10, 50, log=True),
        }
        return objective_score(params)

    study.optimize(objective, n_trials=trials, show_progress_bar=False)
    with mlflow.start_run(run_name="optuna_xgb"):
        mlflow.log_params({"trials": trials, **study.best_params})
        mlflow.log_metric("best_cv_player_mae", study.best_value)
    return study.best_params, float(study.best_value)
