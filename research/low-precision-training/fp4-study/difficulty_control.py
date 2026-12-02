"""Post hoc test of high conversion KL versus random at equal target-difficulty quotas."""
import json
from pathlib import Path
from reference import experiment

if __name__ == "__main__":
    out = [row for seed in (11,23,37) for row in experiment(seed, matched=True)]
    Path("runs/difficulty.json").write_text(json.dumps(out,indent=2)+"\n")
