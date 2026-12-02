"""Four development controls from the follow-up research audit."""
import json
from pathlib import Path
from reference import experiment

if __name__=="__main__":
    rows=[r for s in (11,23,37) for r in experiment(s,matched=True,diverse=True)]
    Path("runs/diversity.json").write_text(json.dumps(rows,indent=2)+"\n")
