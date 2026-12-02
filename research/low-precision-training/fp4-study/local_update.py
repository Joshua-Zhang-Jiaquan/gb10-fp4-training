"""Reload packed model from its deployment directory; access no source weights or remote data."""
import argparse
import json
import math
import os
from pathlib import Path
import time
os.environ["HF_HUB_OFFLINE"]="1"
from native_pilot import Adam, distribution, divergence, evaluate, logits, prepare, torch
from replay_targets import cache, byte_size, replay_kl
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer


def main():
    ap=argparse.ArgumentParser()
    for key in ("deployed","episodes","out"):
        ap.add_argument("--"+key,type=Path,required=True)
    ap.add_argument("--policy",choices=["all","random","hard","drift","no_replay"],required=True)
    ap.add_argument("--seed",type=int,default=11)
    ap.add_argument("--replay-bytes",type=int,default=16*1024*1024)
    ap.add_argument("--cache-topk",type=int,default=0,help="Top-k vocabulary events plus pooled tail; zero stores full targets")
    ap.add_argument("--general-data",type=Path,help="Use an independent heldout text array from a native_pilot data file")
    args=ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    torch.manual_seed(args.seed)
    with torch.device("meta"):
        model=AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(args.deployed,local_files_only=True),dtype=torch.bfloat16).eval()
        prepare(model)
    model.load_state_dict(torch.load(args.deployed/"model.pt",map_location="cpu",weights_only=True),assign=True)
    # Recompute HF nonpersistent positional buffers through a fresh config-only construction.
    # Meta-only buffers are absent from a state dict; copy those constants before moving.
    if any(b.is_meta for b in model.buffers()):
        config_model=AutoModelForCausalLM.from_config(model.config,dtype=torch.bfloat16)
        constants=dict(config_model.named_buffers())
        for name,b in list(model.named_buffers()):
            if b.is_meta:
                owner,attr=name.rsplit(".",1)
                setattr(model.get_submodule(owner),attr,constants[name].detach().clone())
        del config_model
    model.to("cuda")
    tk=AutoTokenizer.from_pretrained(args.deployed,local_files_only=True)
    general=[]
    if args.general_data:
        for text in json.loads(args.general_data.read_text())["heldout"]:
            ids=tk(text,add_special_tokens=False,return_tensors="pt").input_ids[:,:128].cuda()
            if ids.shape[-1]>1:
                general.append(ids)
    opt=Adam(model)
    rows=[]
    records={}
    rng=torch.Generator().manual_seed(args.seed)
    def tokenize(r):
        prompt=tk.encode(r["prompt"],add_special_tokens=False)
        answer=tk.encode(r["answer"],add_special_tokens=False)
        if not prompt or not answer:
            raise ValueError("empty prompt or answer")
        ids=torch.tensor([prompt+answer],device="cuda")
        return ids,len(prompt)-1
    def prediction(r):
        ids,start=tokenize(r)
        return distribution(logits(model,ids[:,:-1])[0,start:]),ids[0,start+1:]
    def selected(scores):
        k=len(scores) if args.policy=="all" else max(1,math.ceil(.1*len(scores)))
        return torch.argsort(scores,descending=True,stable=True)[:k]
    for ep,episode in enumerate(json.loads(args.episodes.read_text())):
        torch.cuda.synchronize()
        t0=time.perf_counter()
        updates=episode["updates"]
        changed={r["key"] for r in updates}
        for key in changed:
            records.pop(key,None)
        replay=[]
        used=sum(len(json.dumps(r).encode()) for r in records.values())
        with torch.no_grad():
            for r in (reversed(list(records.values())) if args.policy!="no_replay" else ()):
                logp,_=prediction(r)
                # Bound actual cached targets and serialized source records. Report both.
                prior=cache(logp,args.cache_topk)
                n=byte_size(prior)
                if used+n<=args.replay_bytes:
                    replay.append((r,prior))
                    used+=n
        def accuracy():
            with torch.no_grad():
                out={}
                for r in episode["tests"]:
                    lp,y=prediction(r)
                    out[r["key"]]=bool(torch.equal(lp.argmax(-1),y))
                return out
        before=accuracy()
        general_before=evaluate(model,general) if general else None
        acquired=replayed=processed=0
        # Pool positions across a microbatch; otherwise one-token numbers could all
        # survive a per-answer 10% mask. Log actual counts after rounding.
        for step,offset in enumerate(range(0,len(updates),8)):
            acquisition=[]
            for r in updates[offset:offset+8]:
                lp,y=prediction(r)
                acquisition.append(-lp.gather(1,y[:,None])[:,0])
            nll=torch.cat(acquisition)
            score=nll.detach() if args.policy!="random" else torch.rand(len(nll),generator=rng).cuda()
            ix=selected(score)
            loss=nll[ix].mean()
            acquired+=len(ix)
            processed+=len(nll)
            if replay and args.policy!="no_replay":
                recent=[]
                for j in range(min(8,len(replay))):
                    record,prior=replay[(step*8+j)%len(replay)]
                    now,_=prediction(record)
                    recent.append(replay_kl(prior,now))
                drift=torch.cat(recent)
                priority=drift.detach() if args.policy=="drift" else torch.rand(len(drift),generator=rng).cuda()
                ri=selected(priority)
                loss=loss+.5*drift[ri].mean()
                replayed+=len(ri)
            loss.backward()
            opt.step()
        replay.clear()
        for r in updates:
            records[r["key"]]=r
        # Cap persistent source records too, including episodes with few cached logits.
        while sum(len(json.dumps(r).encode()) for r in records.values())>args.replay_bytes:
            del records[next(iter(records))]
        rows.append(dict(episode=ep+1,before=before,after=accuracy(),cache_bytes=used,
                         directly_supervised_acquisition=acquired,eligible_acquisition=processed,
                         directly_supervised_retention=replayed))
        rows[-1]["general_nll_before"]=general_before
        rows[-1]["general_nll_after"]=evaluate(model,general) if general else None
        torch.cuda.synchronize()
        rows[-1]["seconds"]=time.perf_counter()-t0
        (args.out/"episodes.json").write_text(json.dumps(rows,indent=2)+"\n")
    torch.save(model.state_dict(),args.out/"model.pt")


if __name__=="__main__":
    main()
