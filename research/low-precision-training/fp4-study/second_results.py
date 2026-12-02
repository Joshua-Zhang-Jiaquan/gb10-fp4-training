"""Generate coverage and document tables, including the locked paired bootstrap."""
import json
from pathlib import Path
from statistics import mean

import numpy as np


def read(name):
    return json.loads((Path("runs")/(name+".json")).read_text())


def tex(name, rows):
    (Path("paper")/(name+".tex")).write_text("".join(" & ".join(r)+r" \\"+"\n" for r in rows))


def main():
    exploration=read("coverage")
    rows=[]
    for arm in ("random","hard","precision","unique_random","unique_hard","unique_precision"):
        values=[r for r in exploration if r["arm"]==arm]
        counts=[r["distinct_selected"] for r in values]
        rows.append((arm.replace("unique_","Unique ").title(),f"{mean(counts):.0f}",
                     f"{mean(r['seen_kl'] for r in values):.5f}",f"{mean(r['unseen_kl'] for r in values):.5f}"))
    tex("coverage",rows)
    by_seed={(r["seed"],r["arm"]):r for r in read("confirm")}
    rows=[]
    for s in (53,71,89):
        a=by_seed[s,"unique_precision"]; b=by_seed[s,"unique_random"]
        rows.append((str(s),str(a["unseen_positions"]),f"{b['unseen_kl']:.5f}",f"{a['unseen_kl']:.5f}"))
    tex("confirm",rows)
    arr=read("diversity")
    rows=[]
    for arm in ("matched_random","matched_precision","trimmed","trimmed_diverse"):
        z=[r for r in arr if r["arm"]==arm]
        rows.append([arm.replace("_"," ").title()]+[f"{r['final_kl']:.5f}" for r in z])
    tex("diversity",rows)
    docs=[read(f"docs{s}") for s in (11,23,37)]
    assert len({tuple(d["article_titles"]) for d in docs})==1
    rows=[]
    metrics={}
    rng=np.random.default_rng(2027)
    sample=rng.integers(32,size=(10000,32))
    for arm in ("initial","all","random","hard","entropy","precision","diverse_only","diverse_kl"):
        m={}
        for field in ("kl","nll"):
            v=np.array([[item[field] for item in d["arms"][arm]["evaluation"]] for d in docs])
            m[field]=v.mean(axis=0)
        metrics[arm]=m
        steps=[d["arms"][arm]["steps"] for d in docs]
        rows.append((arm.replace("_"," ").title(),f"{min(steps)}--{max(steps)}",f"{m['kl'].mean():.5f}",f"{m['nll'].mean():.3f}"))
    tex("documents",rows)
    dif=metrics["diverse_kl"]["kl"]-metrics["hard"]["kl"]
    lo,hi=np.quantile(dif[sample].mean(1),[.025,.975])
    (Path("paper")/"contrast.tex").write_text(f"The paired difference was {dif.mean():+.5f} nats per position (95\\% document-bootstrap interval [{lo:+.5f}, {hi:+.5f}]).\n")
    print("Document primary contrast",dif.mean(),lo,hi)


if __name__=="__main__":
    main()
