"""Exploratory analysis by whether the order-two evaluation prefix occurs in the training pool."""
import json
from pathlib import Path
from reference import experiment

if __name__ == "__main__":
    rows=[r for seed in (11,23,37) for r in experiment(seed,coverage=True)]
    Path("runs/coverage.json").write_text(json.dumps(rows,indent=2)+"\n")
