"""Fixed follow-up on fresh synthetic worlds, per evidence/confirmation-protocol.md."""
import json
from pathlib import Path
from reference import experiment

if __name__=="__main__":
    rows=[r for seed in (53,71,89) for r in experiment(seed,coverage=True)]
    Path("runs/confirm.json").write_text(json.dumps(rows,indent=2)+"\n")
