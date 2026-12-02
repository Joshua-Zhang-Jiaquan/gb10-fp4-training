"""Create deterministic versioned episodes or prepare disjoint WikiText rows from pinned local parquet."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import re


def episodes(seed):
    rng = random.Random(seed)
    entries = {}
    rounds = []
    for t in range(5):
        ids = list(range(t*24,t*24+24))
        if t:
            ids.extend(range((t-1)*24,(t-1)*24+6))
        updates=[]
        for i in ids:
            key=f"Service Z{i:03}"
            value=rng.randrange(10,99)
            if value==entries.get(i):
                value=10+(value-9)%89
            entries[i]=value
            updates.append(dict(key=key,prompt=f"{key} retry interval in seconds:",answer=f" {value}"))
        tests=[dict(key=f"Service Z{i:03}",prompt=f"What is the current retry interval (seconds) for Service Z{i:03}? Answer:",answer=f" {v}") for i,v in entries.items()]
        rounds.append(dict(updates=updates,tests=tests))
    return rounds


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--wiki",type=Path)
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    if args.wiki:
        import pyarrow.parquet as pq
        def passages(split):
            paths=sorted(args.wiki.glob(split+"*.parquet"))
            if not paths:
                raise ValueError(f"missing {split} parquet")
            title=None
            for path in paths:
                for batch in pq.ParquetFile(path).iter_batches(columns=["text"],batch_size=256):
                    for line in batch.column(0).to_pylist():
                        line=line.strip()
                        if re.fullmatch(r"= [^=]+ =",line):
                            title=line
                        elif title and not line.startswith("=") and len(line)>=160:
                            yield title,line
        # One training prefix per article; at most three evaluation rows per article.
        test_titles={title for title,_ in passages("validation")}
        train_titles=set()
        chosen=[]
        used=set()
        for title,line in passages("train"):
            if title not in test_titles and title not in train_titles and line not in used:
                train_titles.add(title)
                chosen.append(line)
                used.add(line)
            if len(chosen)==512:
                break
        held=[]
        title_counts={}
        for title,line in passages("validation"):
            if title_counts.get(title,0)<3 and line not in used:
                title_counts[title]=title_counts.get(title,0)+1
                held.append(line)
                used.add(line)
            if len(held)==128:
                break
        if len(chosen)!=512 or len(held)!=128:
            raise ValueError("insufficient eligible articles or paragraphs")
        data=dict(prompts=chosen,heldout=held,train_articles=len(train_titles),
                  eval_articles=len(title_counts),note="Training and evaluation article titles are disjoint.")
    else:
        data=episodes(2027)
    args.out.write_text(json.dumps(data,indent=2)+"\n")
    print(hashlib.sha256(args.out.read_bytes()).hexdigest(),args.out)


if __name__=="__main__":
    main()
