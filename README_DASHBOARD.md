# Results dashboard

A small Streamlit dashboard with an overview and match explorer. It displays
saved historical test predictions, including predicted and actual winners,
win probabilities, scores, and pre-match statistics.

## Get the branch

For a new checkout:

```sh
git clone --branch dashboard/results https://github.com/mlong5/SportPredictorCS450.git
cd SportPredictorCS450
```

If you already have the repo, commit or stash your work first, then:

```sh
git fetch origin
git switch dashboard/results
git pull --ff-only
```

## Run locally

Use Python 3.11 or newer (tested with 3.11). Run these commands from the repo root.
No Streamlit account or API key is needed.

### Windows / PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py
```

### macOS / Linux

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run streamlit_app.py
```

Open http://localhost:8501 (or the URL printed in your terminal).
Stop the server with Ctrl+C. For later runs, just use the last command.
Saved results are included, so you do not need to train the model first.

## Refresh results after changing the model

The dashboard does not automatically use changes from another Git branch.
Merge the desired model changes into the branch containing the dashboard,
resolve any conflicts, and then regenerate results:

```powershell
# Windows
.\.venv\Scripts\python.exe dashboard_data.py
```

```sh
# macOS / Linux
.venv/bin/python dashboard_data.py
```

Refresh the browser afterward. The exporter imports the local `main.py`, trains
and evaluates it, and rewrites `data/dashboard/metrics.json`, `predictions.csv`,
and `matches.csv`. Commit those updated files if teammates should see the new
results without rerunning training.

Algorithm or parameter changes can reuse the dashboard if the export interface
stays compatible. Keep `build_match_rows(..., include_metadata=True)` and the
`train_and_evaluate` return fields (`cutoff`, `predicted`, `probabilities`).
Changes to feature names or data structures may also require updating
`dashboard_data.py`; the exporter currently lists the features explicitly.
The exporter uses the default history constants in `main.py`, not command-line
options passed to a separate `main.py` run.

The normal console command, `python main.py`, still works. Filtering the
dashboard only filters saved results; it does not retrain or predict live matches.
