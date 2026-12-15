# NFL Big Data Bowl 2027: Combine to Field

An evidence-first portfolio project linking NFL Scouting Combine tracking to later regular-season outcomes. The competition deliverable is a focused analytical writeup with a public Kaggle notebook; the planned deployed product is a separate portfolio deliverable. The [competition brief](https://www.kaggle.com/competitions/nfl-big-data-bowl-2027/overview/submission-requirements) gives a final deadline of **January 6, 2027 at 23:59 UTC** and requires a Combine-to-NFL linkage.

## Current stage

The research notebooks are **excluded from GitHub**. The competition notebook is [public on Kaggle](https://www.kaggle.com/code/alberttableau/nfl-2027-pass-rush-distance-audit). Run `notebooks/01_data_audit.ipynb` first; it inventories competition CSVs, hashes files, checks quality with Great Expectations, and measures player-ID overlap. `notebooks/02_receiver_separation_validated.ipynb` tests receiver separation, `notebooks/03_ol_pressure_research.ipynb` tests offensive-line pressure, `notebooks/04_contextual_ol_mirror_research.ipynb` tests lateral reversal recovery with play context, and `notebooks/05_wr_go_route_probe.ipynb` checks a route-matched receiver hypothesis. `notebooks/06_distance_trap_submission.ipynb` is the self-contained local source of the competition entry. Notebooks 03–06 have paired local `.py` sources for repeatable execution.

The first research question asks whether Combine comeback-route movement adds information about later wide-receiver separation beyond standard Combine measurements. The first outcome is rookie-season median separation at pass forward. This is a regression task; classification would require a separate, meaningful binary outcome.

The current product is an **evidence and drill diagnostics service**. The football question is whether pre-draft offensive-line mirror-drill tracking improves forecasts of rookie regular-season pressure allowed beyond position and traditional Combine measurements. We used a player-level 2023–2024 development set and held out the 2025 cohort. Because the incremental tracking signal failed the release gate, the API serves an observed position reference and descriptive drill percentiles rather than an individual prospect ranking.

## Submitted competition entry

The self-contained local notebook `notebooks/06_distance_trap_submission.ipynb` investigates a concrete scouting error in the official tracking files. In all three Combine cohorts, reported `dis` behaves approximately like squared frame displacement, although the data dictionary calls it distance in yards. Game `dis` behaves like ordinary distance. Reconstructing pass-rush drill path from x/y moves **25 of 44** 2025 participants by at least ten within-year movement rank places compared with summing Combine `dis`. Among 70 rookie pass rushers with at least 50 recorded get-off plays, the apparent Combine `dis`–get-off correlation is present in each cohort, while reconstructed path length has no consistent relationship. Position-adjusted intervals span zero, so this is a measurement and decision-quality finding, not a prospect forecast. The Kaggle notebook completed successfully and is public; the competition writeup shows **Submitted!** to its owner in Kaggle. The writeup URL currently returns 404 to an anonymous visitor, so the portfolio links to the public notebook instead. `python -m batch.distance_study` reproduces the notebook's aggregate statistics from raw CSVs for the API and dashboard. The dashboard includes the same three figures plus interactive cohort views; no notebook or competition CSV is committed to GitHub.

## Measured findings from the notebook runs

- The official download contains nine CSVs and 510 Combine prospects; 497 appear in the player-play table. The full Combine tracking key `(event_id, entity_type, nfl_id, time)` has no duplicates in this copy.
- The [competition data dictionary](https://www.kaggle.com/competitions/nfl-big-data-bowl-2027/data) defines speed in both tracking files as yards per second. Coordinate displacement divided by speed × frame duration is 0.994 for Combine tracking and 1.014 for sampled game tracking. Combine `dis` behaves approximately like **squared** coordinate displacement (median `dis / step²` 0.962), while game `dis` behaves like ordinary displacement (median `dis / step` 0.999). Use coordinate differences for path length. Earlier mph and distance claims were incorrect; the receiver experiment has been rerun with corrected units.
- For wide receivers, 69 players have at least 20 measured, eligible rookie regular-season routes: 28 from 2023, 21 from 2024, and 20 from 2025. Players without routes have an undefined separation outcome. The 2025 cohort is the initial holdout.
- After correcting the speed unit, development CV selects traditional-only Ridge (MAE **0.3980**) by a very small margin over tuned XGBoost with tracking (**0.3983**). Ridge's player MAE on the 20-player 2025 cohort is **0.3213**, versus **0.4471** for a median baseline. The 2025 cohort was opened before this correction, so this comparison is exploratory. The corrected experiment does not establish added predictive value from tracking.
- The validated model notebook passed **18 raw-data checks** and **15 post-cleaning checks**, including uniqueness and foreign-key checks on the full relevant tables. No numeric parse errors or out-of-range values required repair in this data copy. Missing Combine measurements remain missing until fold-specific imputers are fitted.
- The split is assigned by draft cohort **before cleaning**: 2023–2024 development, 2025 holdout. Among labeled receivers, this yields 49 development players and 20 holdout players. Error analysis uses development out-of-fold predictions and holdout predictions; it never presents training residuals as validation results.
- Development signed error changed direction by cohort for the CV-selected model (−0.136 for 2023 and +0.176 for 2024). On the holdout, receivers with 20–99 measured routes had MAE 0.602 (5 players), versus 0.244 for 250 or more routes (7 players). These small-group diagnostics suggest cohort and playing-opportunity sensitivity, not a confirmed causal effect.

The small two-layer MLP benchmark also trailed the simpler models in development CV. A sequence model should be considered only with a defensible pretraining design and player-level validation. Do not promote a prospect forecast without an independent validation cohort.

The offensive-line notebook has 38 development and 20 holdout players with at least 50 recorded rookie pass-block opportunities. On the 2025 holdout, the position baseline achieved **2.04 percentage points** player MAE; the CV-selected tuned XGBoost achieved **2.25 points**, traditional-only Ridge **2.12 points**, and tracking-augmented Ridge **2.22 points**. The paired 95% player-bootstrap interval for combined minus traditional Ridge MAE was −0.10 to +0.31 percentage points. Neither model showed reliable incremental value. The same ordering held at 20 and 100 minimum opportunities. The exploratory Combine mirror-speed to early in-game pass-block speed rank correlation was 0.03 in development and 0.10 in the 2025 cohort. These results are descriptive and cannot support a scouting ranking claim.

The follow-up context-aware notebook uses 23,368 eligible pass blocks from 58 linemen. Mirror-drill normalized reversal recovery shifts from cohort medians of 0.181 and 0.196 in 2023–24 to 0.121 in 2025. Adding recovery to context and traditional measurements lowers leave-one-season-out development player MAE by 0.40 percentage points, but its player-bootstrap interval includes zero. In the **previously opened** 2025 cohort it raises error from 2.18 to 2.89 percentage points; the paired interval for the increase is about +0.09 to +1.35 points. The separate slide-and-shuffle to early game lateral-movement correlations are 0.19, −0.02, and 0.26 by cohort, with 18–20 players each. The observed distribution shift does not establish its cause. The full local result is `reports/ol_context/research_report.json`. No individual prospect model is released.

The route-matched receiver screen covers 62 rookies with at least ten measured GO routes. A fixed early-speed feature from the Combine GO drill did not beat a context-only model on either 2023↔2024 development direction. Direct Combine-to-game early-speed rank correlations were −0.08 and −0.14 in 2023 and 2024; the positive 2025 correlation comes from only 14 players in a previously opened cohort. Eight eligible receivers lacked the GO drill. The local report is `reports/wr_go/research_report.json`; no route-speed or separation model is released.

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
7. Run `notebooks/04_contextual_ol_mirror_research.ipynb` for the exploratory follow-up. It writes quality gates, cleaning and cohort logs, model comparisons, paired uncertainty, and interactive Plotly charts to `reports/ol_context/`. The final cell streams the three large game-tracking CSVs. Its 2025 results are explicitly marked as previously examined.
8. Run `notebooks/05_wr_go_route_probe.ipynb` for the documented route-matched receiver screen. It checks GO-drill coverage, compares fixed context and Combine models by development season, and streams GO-route game tracking into `reports/wr_go/`. Its 2025 results are exploratory.
9. Run `notebooks/06_distance_trap_submission.ipynb` to reproduce the competition candidate. It reads only the Kaggle CSVs, runs the physics audit, reconstructs pass-rush path, evaluates the rookie get-off link, and saves three figures plus `research_report.json` to `reports/submission_candidate/` locally. It also runs in Kaggle when the competition dataset is attached.
10. Reproduce both aggregate service artifacts from scripts. The offensive-line pipeline reruns Great Expectations gates, cleaning, feature building, development CV, Optuna, MLflow, locked 2025 evaluation, and refits a position reference. The distance-study pipeline reproduces the published notebook's field checks, movement rank changes, and exploratory rookie get-off analysis:

   ```bash
   .venv/bin/pip install -e . -r requirements-service.lock.txt
   .venv/bin/python -m batch.run --data-dir data/raw --root .
   .venv/bin/python -m batch.distance_study --data-dir data/raw --output artifacts/distance_study.json
   .venv/bin/python -m unittest discover -s tests -v
   ```

   The scripts write `artifacts/ol_reference.json`, `artifacts/distance_study.json`, and local pipeline reports. Both service artifacts contain aggregates only; the distance-study artifact matches the notebook's cohort statistics.

11. Run the API and dashboard locally:

   ```bash
   .venv/bin/uvicorn api.main:app --host 127.0.0.1 --port 8000
   .venv/bin/streamlit run src/api/dashboard.py
   ```

   Visit `http://127.0.0.1:8000/docs` for the API and `http://localhost:8501` for the dashboard. The dashboard leads with the pass-rush distance finding, the notebook's three figures, interactive cohort charts, and its decision limit. `GET /distance-study` serves the same aggregate evidence. `POST /tracking-audit` accepts one 10 Hz `time_ms,x,y,speed,dis` event and shows coordinate-based path length and the observed `dis` encoding; the dashboard offers a synthetic example and CSV upload. The earlier offensive-line section uses [the example CSV](examples/mirror_drill_sample.csv) or a user upload. `POST /assess` returns descriptive drill percentiles and an observed position reference, not an individual NFL pressure forecast.

   For batch assessment, pass a CSV with `prospect_id,position,time_ms,speed` columns to `python -m batch.assess_csv input.csv output.json`. The batch job uses the same inference function as the API.

12. Run both services in Docker after step 10:

   ```bash
   docker compose up --build
   ```

   Docker includes only the two small aggregate artifacts; `.dockerignore` excludes competition CSVs, processed player tables, reports, MLflow runs, and credentials.

## Source layout

```text
src/
  feature_pipeline/     load.py, preprocessing.py, feature_engineering.py, quality.py, tracking_physics.py, distance_study.py
  training_pipeline/    train.py, tune.py, evaluate.py
  inference_pipeline/   assess.py, study.py
  batch/                run.py, assess_csv.py, distance_study.py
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
