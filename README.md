# NFL Big Data Bowl 2027: Combine to Field

An evidence-first portfolio project linking NFL Scouting Combine tracking to later regular-season outcomes. The competition deliverable is a focused analytical writeup with a public Kaggle notebook; the planned deployed product is a separate portfolio deliverable. The [competition brief](https://www.kaggle.com/competitions/nfl-big-data-bowl-2027/overview/submission-requirements) gives a final deadline of **January 6, 2027 at 23:59 UTC** and requires a Combine-to-NFL linkage.

## Current stage

Start with [the data audit notebook](notebooks/01_data_audit.ipynb). It inventories local competition CSVs, records SHA-256 hashes, profiles schemas and missingness, runs initial Great Expectations checks, and measures player-ID overlap. [The validated receiver pipeline notebook](notebooks/02_receiver_separation_validated.ipynb) is the first research experiment. [The offensive-line research notebook](notebooks/03_ol_pressure_research.ipynb) is the current candidate: it compares Combine pass-protection mirror-drill movement with rookie regular-season pressure allowed and an early in-game movement summary. Its paired [notebook source](notebooks/03_ol_pressure_research.py) is kept for review and regeneration. The original `02_receiver_separation.ipynb` is retained as the first experiment and may be open in Jupyter.

The first research question asks whether Combine comeback-route movement adds information about later wide-receiver separation beyond standard Combine measurements. The first outcome is rookie-season median separation at pass forward. This is a regression task; classification would require a separate, meaningful binary outcome.

The current product is an **evidence and drill diagnostics service**. The football question is whether pre-draft offensive-line mirror-drill tracking improves forecasts of rookie regular-season pressure allowed beyond position and traditional Combine measurements. We used a player-level 2023–2024 development set and held out the 2025 cohort. Because the incremental tracking signal failed the release gate, the API serves an observed position reference and descriptive drill percentiles rather than an individual prospect ranking.

## Measured findings from the notebook runs

- The official download contains nine CSVs and 510 Combine prospects; 497 appear in the player-play table. The full Combine tracking key `(event_id, entity_type, nfl_id, time)` has no duplicates in this copy.
- A distance-versus-speed/time check gives a median ratio of 0.483 for Combine player tracking and 1.014 for sampled game tracking. This is consistent with Combine speed in mph and game speed in yards/second; the modeling notebook converts Combine speed explicitly. Field documentation should still be checked before interpreting acceleration units.
- For wide receivers, 69 players have at least 20 measured, eligible rookie regular-season routes: 28 from 2023, 21 from 2024, and 20 from 2025. Players without routes have an undefined separation outcome. The 2025 cohort is the initial holdout.
- The first development CV selected tuned XGBoost with combined features by a very small margin over traditional-only Ridge (MAE 0.394 versus 0.398). On the 20-player 2025 holdout, XGBoost's MAE was 0.386, while traditional-only Ridge's was 0.321. The paired player bootstrap interval for XGBoost minus Ridge MAE spans about −0.032 to +0.158. **These results do not establish added predictive value from tracking.** They are exploratory and should not be used to reselect a model against the opened holdout.
- The validated model notebook passed **18 raw-data checks** and **15 post-cleaning checks**, including uniqueness and foreign-key checks on the full relevant tables. No numeric parse errors or out-of-range values required repair in this data copy. Missing Combine measurements remain missing until fold-specific imputers are fitted.
- The split is assigned by draft cohort **before cleaning**: 2023–2024 development, 2025 holdout. Among labeled receivers, this yields 49 development players and 20 holdout players. Error analysis uses development out-of-fold predictions and holdout predictions; it never presents training residuals as validation results.
- Development signed error changed direction by cohort for the CV-selected model (−0.136 for 2023 and +0.176 for 2024). On the holdout, receivers with 20–99 measured routes had MAE 0.602 (5 players), versus 0.244 for 250 or more routes (7 players). These small-group diagnostics suggest cohort and playing-opportunity sensitivity, not a confirmed causal effect.

The small two-layer MLP benchmark also trailed the simpler models in development CV. A sequence model should be considered only with a defensible pretraining design and player-level validation. The next research step is route/coverage sensitivity and a stronger prospective validation plan, before promoting any model to production.

The offensive-line notebook has 38 development and 20 holdout players with at least 50 recorded rookie pass-block opportunities. On the 2025 holdout, the position baseline achieved **2.04 percentage points** player MAE; the CV-selected tuned XGBoost achieved **2.25 points**, traditional-only Ridge **2.12 points**, and tracking-augmented Ridge **2.22 points**. The paired 95% player-bootstrap interval for combined minus traditional Ridge MAE was −0.10 to +0.31 percentage points. Neither model showed reliable incremental value. The same ordering held at 20 and 100 minimum opportunities. The exploratory Combine mirror-speed to early in-game pass-block speed rank correlation was 0.03 in development and 0.10 in the 2025 cohort. These results are descriptive and cannot support a scouting ranking claim.

## Local setup

1. Join the [Kaggle competition](https://www.kaggle.com/competitions/nfl-big-data-bowl-2027) and accept its rules. Configure the Kaggle CLI using a token file or environment variable. Keep credentials outside this repository.
2. Create a Python 3.13 environment and install the tested notebook dependency snapshot:

   ```bash
   python -m venv .venv
   .venv/bin/pip install -r requirements-notebook.lock.txt
   ```

3. Download competition files into `data/raw/`. Keep this directory immutable after ingestion. Use `data/processed/` for derived feature tables and split manifests; both directories exist in a fresh clone, but their data files are ignored by Git.

   ```bash
   mkdir -p data/raw
   .venv/bin/kaggle competitions files nfl-big-data-bowl-2027
   .venv/bin/kaggle competitions download nfl-big-data-bowl-2027 -p data/raw --unzip
   ```

   The command syntax follows the [official Kaggle CLI documentation](https://github.com/Kaggle/kaggle-cli/blob/main/docs/competitions.md). Kaggle requires the account used by the CLI to accept the competition rules before downloading. If the data are already elsewhere, set `NFL_BDB_DATA_DIR` to that directory before launching Jupyter. In a Kaggle notebook the audit also checks `/kaggle/input/nfl-big-data-bowl-2027`.

   This workspace keeps the nine extracted CSVs directly in `data/raw/`, so existing cells that read `data_dir / "players.csv"` also work. The validated notebook resolves file paths through notebook 01's manifest, including a nested Kaggle extraction layout.

4. Run `notebooks/01_data_audit.ipynb` from top to bottom. The notebook writes metadata-only reports to `reports/audit/`, which Git ignores.
5. Install the modeling dependency snapshot and run `notebooks/02_receiver_separation_validated.ipynb`. It writes source and eligible-player split manifests plus derived feature tables to `data/processed/`. The raw and cleaned quality reports, cleaning log, missingness table, error slices, interactive Plotly chart, and model comparison live in `reports/model/`. Model artifacts are in `artifacts/`, and MLflow uses a local SQLite store in `mlruns/`. Git ignores generated data and reports.

   ```bash
   .venv/bin/pip install -r requirements-model.lock.txt
   ```

6. Run `notebooks/03_ol_pressure_research.ipynb` from top to bottom. The last game-tracking cell streams all three large season files and writes its summary to `data/processed/`; notebook results and Plotly figures go to `reports/ol_pressure/`. The notebook explicitly records the 2025 holdout decision and opportunity-threshold sensitivity.
7. Reproduce the service artifact from scripts. This reruns Great Expectations gates, cleaning, feature building, development CV, Optuna, MLflow, locked 2025 evaluation, and refits an aggregate position reference on all three cohorts after evaluation:

   ```bash
   .venv/bin/pip install -e . -r requirements-service.lock.txt
   .venv/bin/python -m batch.run --data-dir data/raw --root .
   .venv/bin/python -m unittest discover -s tests -v
   ```

   The script writes `artifacts/ol_reference.json` plus `reports/ol_pipeline/`. It does not export player-level rows in the service artifact. The 2025 comparison in the script should match the notebook's headline metrics.

8. Run the API and dashboard locally:

   ```bash
   .venv/bin/uvicorn api.main:app --host 127.0.0.1 --port 8000
   .venv/bin/streamlit run src/api/dashboard.py
   ```

   Visit `http://127.0.0.1:8000/docs` for the API and `http://localhost:8501` for the dashboard. The dashboard opens with a synthetic drill you can explore using the position selector and speed slider; you can also upload [the example CSV](examples/mirror_drill_sample.csv) or your own data. `/assess` accepts one 10 Hz mirror drill with 20–500 frames of `time_ms` and `speed`; it checks sampling quality and returns an approximate position percentile, plus the aggregate observed rookie pressure-rate reference and its player-bootstrap interval. It does **not** infer a player's individual NFL pressure rate.

   For batch assessment, pass a CSV with `prospect_id,position,time_ms,speed` columns to `python -m batch.assess_csv input.csv output.json`. The batch job uses the same inference function as the API.

9. Run both services in Docker after step 7:

   ```bash
   docker compose up --build
   ```

   Docker includes only the small aggregate artifact; `.dockerignore` excludes competition CSVs, processed player tables, reports, MLflow runs, and credentials.

## Source layout

```text
src/
  feature_pipeline/     load.py, preprocessing.py, feature_engineering.py, quality.py
  training_pipeline/    train.py, tune.py, evaluate.py
  inference_pipeline/   assess.py
  batch/                run.py, assess_csv.py
  api/                  main.py, dashboard.py
```

## Planned stages and decision gates

| Stage | Output | Gate before advancing |
|---|---|---|
| 1. Audit | File manifest, schemas, quality report, join coverage | Target can be defined from observed fields and enough independent players |
| 2. Research notebook | Cohort definition, fixed follow-up window, tracking features, baseline comparisons | No post-Combine feature leakage; player-level holdout and honest uncertainty |
| 3. Model notebook | Ridge/XGBoost/MLP comparison, Optuna, MLflow, 2025 holdout, uncertainty | **Tracking release gate failed**; serve evidence and reference only |
| 4. Production code | `src/feature_pipeline`, `training_pipeline`, `inference_pipeline`, `batch`, and `api`; tests and UI | Pipeline and API smoke checks pass; container checks documented below |
| 5. Delivery | Docker, GitHub Actions, AWS App Runner infrastructure | Local image and cloud release need the setup in [infra/README.md](infra/README.md) |

For the competition, prioritize a sound, narrow football finding and clear visualization. For the portfolio, the deployed interface should show evidence, uncertainty, data quality, and limitations as well as predictions. The HouseTS link supplied as a workflow example is a housing forecasting dataset and is not an NFL data source.

Competition files and credentials must not be committed. Review the current competition rules before publishing raw data, derived player-level records, model artifacts, or a hosted demo.
