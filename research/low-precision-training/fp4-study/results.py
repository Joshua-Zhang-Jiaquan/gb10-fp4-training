"""Generate tables from CPU run records for the interim paper."""
import json
from pathlib import Path
import statistics as st

data=json.loads(Path("runs/reference.json").read_text())
root=Path("paper")
rows=[]
for arm in ("all","random","hard","precision"):
    arm_rows=[r for r in data["recovery"] if r["arm"]==arm]
    rows.append(f"{arm.title()} & {arm_rows[0]['selected']:,} & {st.mean(r['final_kl'] for r in arm_rows):.6f} "+r"\\")
(root/"recovery.tex").write_text("\n".join(rows)+"\n")
rows=[]
for policy in ("all","random","no_replay","random_replay","drift"):
    matching=[r for r in data["continual"] if r["episode"]==5 and r["policy"]==policy]
    values=[st.mean(r[k] for r in matching) for k in ("new","replacement","unchanged")]
    rows.append(policy.replace("_"," ").title()+" & "+" & ".join(f"{100*v:.1f}" for v in values)+" "+r"\\")
(root/"stream.tex").write_text("\n".join(rows)+"\n")

qwen=[json.loads((Path("runs")/f"qwen{s}.json").read_text()) for s in (11,23,37)]
rows=[]
for name in ("initial","all","random","hard","precision"):
    values=[r["initial_heldout_kl"] if name=="initial" else r["arms"][name]["heldout_kl"] for r in qwen]
    rows.append(name.title()+" & "+" & ".join(f"{v:.4f}" for v in values)+" "+r"\\")
(root/"qwen.tex").write_text("\n".join(rows)+"\n")
ctrl=json.loads(Path("runs/difficulty.json").read_text())
values=[st.mean(r["final_kl"] for r in ctrl if r["arm"]==name) for name in ("matched_precision","matched_random")]
(root/"difficulty.tex").write_text(f"Mean held-out KL was {values[0]:.6f} for high divergence and {values[1]:.6f} for random selection within the same difficulty strata.\n")
