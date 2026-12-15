# Data access and released aggregates

The nine raw NFL Big Data Bowl 2027 CSVs are downloaded from Kaggle after accepting the [competition rules](https://www.kaggle.com/competitions/nfl-big-data-bowl-2027/rules). The rules restrict redistribution of competition data to people who have not accepted them, so raw CSVs stay in `data/raw/` and are ignored by Git.

```bash
python -m venv .venv
.venv/bin/pip install -r requirements-notebook.lock.txt
mkdir -p data/raw data/processed
.venv/bin/kaggle competitions download nfl-big-data-bowl-2027 -p data/raw --unzip
```

The checked-in `artifacts/distance_study.json` and `artifacts/ol_reference.json` are small, cohort-level aggregates. They contain no individual player rows. The FastAPI and Streamlit services read these files directly, so the UI and Docker image run after a fresh clone without downloading the raw CSVs. To recompute the distance study from the Kaggle download, run:

```bash
.venv/bin/pip install -r requirements-model.lock.txt -e .
.venv/bin/python -m batch.distance_study --data-dir data/raw --output artifacts/distance_study.json
```

The exact competition notebook is `notebooks/06_distance_trap_submission.ipynb` and is also [public on Kaggle](https://www.kaggle.com/code/alberttableau/nfl-2027-pass-rush-distance-audit). Its `.py` source is beside it.
