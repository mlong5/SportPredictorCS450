"""Generate dashboard files with the existing model: python dashboard_data.py."""
import hashlib
import json
from importlib.metadata import version
from pathlib import Path

import duckdb
import numpy as np
from sklearn.metrics import accuracy_score, roc_auc_score
import main

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "data" / "dashboard"


def export_results():
    database = ROOT / "data" / "vct.duckdb"
    players = main.add_derived_stats(main.load_player_matches(database))
    players = main.add_player_history(players, main.LOOKBACK, main.MIN_HISTORY)
    teams = main.build_team_rows(players, main.LOOKBACK, main.MIN_HISTORY)
    features = [f"hist_{s}" for s in main.PLAYER_STATS] + ["recent_winrate", "team_elo", "roster_continuity"]
    matches = main.build_match_rows(teams, features, include_metadata=True)
    result = main.train_and_evaluate(matches)
    cutoff = result["cutoff"]
    with duckdb.connect(str(database), read_only=True) as con:
        names = dict(con.execute("SELECT team_id, team_name FROM teams").fetchall())
        details = con.execute("SELECT match_id, team0_id, score0, score1, event FROM matches").df()
    display = matches.merge(details, on="match_id", how="left", validate="one_to_one", sort=False)
    for side in ["a", "b"]:
        display[f"team_{side}"] = display[f"{side}_team_id"].map(names).fillna(display[f"{side}_team_id"].astype(str))
        display[f"score_{side}"] = np.where(display[f"{side}_team_id"] == display.team0_id, display.score0, display.score1)
    display["actual_winner"] = np.where(display.team_a_win == 1, display.team_a, display.team_b)
    display["split"] = np.where(np.arange(len(display)) < cutoff, "Training", "Test")
    test = display.iloc[cutoff:].copy()
    test["probability_a"] = result["probabilities"]
    test["predicted_winner"] = np.where(result["predicted"] == 1, test.team_a, test.team_b)
    test["win_probability"] = np.where(result["predicted"] == 1, test.probability_a, 1-test.probability_a)
    test["correct"] = result["predicted"] == test.team_a_win
    metrics = {
        "train_count": cutoff, "test_count": len(test), "correct": int(test.correct.sum()),
        "accuracy": float(test.correct.mean()),
        "winrate_accuracy": accuracy_score(test.team_a_win, (test.diff_recent_winrate > 0).astype(int)),
        "elo_accuracy": accuracy_score(test.team_a_win, (test.diff_team_elo > 0).astype(int)),
        "auc": roc_auc_score(test.team_a_win, test.probability_a) if test.team_a_win.nunique() == 2 else None,
        "lookback": main.LOOKBACK, "min_history": main.MIN_HISTORY, "seed": main.RANDOM_SEED,
        "database_sha256": hashlib.sha256(database.read_bytes()).hexdigest(),
        "versions": {p: version(p) for p in ["duckdb", "numpy", "pandas", "scikit-learn"]},
    }
    OUT.mkdir(exist_ok=True)
    display.to_csv(OUT / "matches.csv", index=False)
    test.to_csv(OUT / "predictions.csv", index=False)
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"Dashboard results saved to {OUT}")


if __name__ == "__main__":
    export_results()
