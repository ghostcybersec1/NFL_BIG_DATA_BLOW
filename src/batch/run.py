"""CLI orchestrator from verified CSVs to an aggregate service artifact."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import mlflow
from feature_pipeline.load import source_manifest, load_sources, resolve_data_dir
from feature_pipeline.quality import quality_gate, clean_quality_gate
from feature_pipeline.feature_engineering import build_features
from feature_pipeline.schema import POSITION, TRADITIONAL, TRACKING
from training_pipeline.evaluate import evaluate
from training_pipeline.train import reference_artifact


def run(data_dir: Path, root: Path, trials: int = 12) -> dict:
    data_dir = resolve_data_dir(data_dir)
    root = root.resolve()
    processed, reports, artifacts, mlruns = [root / name for name in
                                            ["data/processed", "reports/ol_pipeline", "artifacts", "mlruns"]]
    for path in [processed, reports, artifacts, mlruns]:
        path.mkdir(parents=True, exist_ok=True)
    fingerprints = source_manifest(data_dir)
    frames = load_sources(data_dir)
    quality_gate(frames).to_csv(reports / "quality_raw.csv", index=False)
    table, source_split, cleaning = build_features(frames)
    source_split.to_csv(processed / "ol_source_split_manifest.csv", index=False)
    table.to_csv(processed / "ol_rookie_pressure_features.csv", index=False)
    cleaning.to_csv(reports / "cleaning_log.csv", index=False)
    clean_quality_gate(table).to_csv(reports / "quality_clean.csv", index=False)
    table[table.pass_block_snaps.ge(50)].groupby("split")[POSITION+TRADITIONAL+TRACKING].apply(
        lambda frame: frame.isna().sum()).T.to_csv(reports / "feature_missingness.csv")
    report = evaluate(table, "sqlite:///"+str((mlruns / "mlflow.db").resolve()), fingerprints, trials=trials)
    report["source_sha256"] = fingerprints
    (reports / "evaluation.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    artifact = reference_artifact(table, report, fingerprints)
    artifact_path = artifacts / "ol_reference.json"
    artifact_path.write_text(json.dumps(artifact, indent=2, allow_nan=False))
    mlflow.set_tracking_uri("sqlite:///"+str((mlruns / "mlflow.db").resolve()))
    mlflow.set_experiment("nfl2027_ol_pipeline")
    with mlflow.start_run(run_name="released_position_reference"):
        mlflow.log_params({"release_decision": report["release_decision"],
                           "source_manifest_sha256": hashlib.sha256(
                               json.dumps(fingerprints, sort_keys=True).encode()).hexdigest(),
                           "reference_refit": "2023-2025_eligible_players"})
        mlflow.log_metrics({"holdout_position_"+name: value
                            for name, value in report["holdout_position"].items()})
        mlflow.log_artifact(str(artifact_path))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--trials", type=int, default=12)
    args = parser.parse_args()
    report = run(args.data_dir, args.root, args.trials)
    print(json.dumps({"release_decision": report["release_decision"],
                      "holdout_position": report["holdout_position"],
                      "holdout_selected": report["holdout_selected"]}, indent=2))


if __name__ == "__main__":
    main()
