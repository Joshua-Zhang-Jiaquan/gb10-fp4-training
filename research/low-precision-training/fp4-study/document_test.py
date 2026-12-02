"""Locked document-disjoint transfer experiment. See evidence/document-protocol.md."""
import argparse
import copy
import hashlib
import json
import re
from pathlib import Path

import pyarrow.parquet as pq
import torch
from torch.nn.functional import normalize
from transformers import AutoModelForCausalLM, AutoTokenizer
from qwen_reference import convert


def documents(path,tok):
    docs={}
    title=None
    for text in pq.read_table(path,columns=["text"])["text"].to_pylist():
        text=text.strip()
        if re.fullmatch(r"= [^=]+ =",text):
            title=text
        elif title and title not in docs and text and not text.startswith("="):
            ids=tok.encode(text,add_special_tokens=False)
            if len(ids)>=40:
                docs[title]=ids[:26]
    keys=sorted(docs,key=lambda k:hashlib.sha256(k.encode()).hexdigest())[:48]
    assert len(keys)==48
    return keys,torch.tensor([docs[k] for k in keys])


def masks(kl,nll,ent,state,random):
    count=kl.numel()//10
    def order(x):
        return torch.argsort(x.ravel(),descending=True,stable=True)
    def diverse(pool):
        h=normalize(state.reshape(kl.numel(),-1).float()[pool],dim=-1)
        ix=[0]
        d=1-h@h[0]
        while len(ix)<count:
            d[ix]=-torch.inf
            j=int(d.argmax())
            ix.append(j)
            d=torch.minimum(d,1-h@h[j])
        return pool[ix]
    ranking={k:order(v)[:count] for k,v in dict(random=random,hard=nll,entropy=ent,precision=kl).items()}
    ranking.update(all=torch.arange(kl.numel()),diverse_kl=diverse(order(kl)[:4*count]),diverse_only=diverse(order(random)[:4*count]))
    return {k:torch.zeros(kl.numel(),dtype=torch.bool).scatter_(0,v,True).reshape_as(kl) for k,v in ranking.items()}


def main():
    ap=argparse.ArgumentParser()
    for key in ("model","wiki","out"):
        ap.add_argument("--"+key,required=True,type=Path)
    ap.add_argument("--seed",type=int,required=True)
    a=ap.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(a.seed)
    tok=AutoTokenizer.from_pretrained(a.model,local_files_only=True)
    names,natural=documents(a.wiki,tok)
    hi=AutoModelForCausalLM.from_pretrained(a.model,dtype=torch.bfloat16,local_files_only=True).eval().requires_grad_(False)
    lo=copy.deepcopy(hi)
    convert(lo)
    def pred(m,x,hidden=False):
        o=m(input_ids=x[:,:-1],use_cache=False,output_hidden_states=hidden)
        return o.logits[:,15:].float().log_softmax(-1),o.hidden_states[-1][:,15:] if hidden else None
    def kl(p,q):
        return (p.exp()*(p-q)).sum(-1)
    def nll(p,x):
        return -p.gather(-1,x[:,-10:,None])[:,:,0]
    with torch.no_grad():
        train=torch.cat([lo.generate(x,attention_mask=torch.ones_like(x),do_sample=True,temperature=.8,top_p=.95,
            min_new_tokens=10,max_new_tokens=10,pad_token_id=tok.eos_token_id) for x in natural[:16,:16].split(4)])
        test=natural[16:]
        target=torch.cat([pred(hi,x)[0] for x in train.split(4)])
        dev=torch.cat([pred(hi,x)[0] for x in test.split(4)])
        del hi
        start=[pred(lo,x,True) for x in train.split(4)]
        lp=torch.cat([p for p,h in start])
        states=torch.cat([h for p,h in start])
        rng=torch.Generator().manual_seed(a.seed+50)
        chosen=masks(kl(target,lp),nll(lp,train),-(lp.exp()*lp).sum(-1),states,torch.rand(lp.shape[:2],generator=rng))
        del start,lp,states
    @torch.no_grad()
    def evaluate():
        rows=[]
        for j,x in enumerate(test.split(4)):
            p=pred(lo,x)[0]
            vals=kl(dev[4*j:4*j+len(x)],p).mean(-1)
            rows.extend(dict(kl=v.item(),nll=n.item()) for v,n in zip(vals,nll(p,x).mean(-1),strict=True))
        return rows
    rows={"initial":dict(evaluation=evaluate(),steps=0)}
    params=[p for p in lo.parameters() if p.requires_grad]
    original=[p.detach().clone() for p in params]
    perms=[torch.randperm(len(train),generator=rng) for _ in range(2)]
    for name,mask in chosen.items():
        with torch.no_grad():
            for p,v in zip(params,original,strict=True):
                p.copy_(v)
        opt=torch.optim.AdamW(params,lr=1e-4,weight_decay=0)
        steps=0
        for perm in perms:
            for ix in perm.split(4):
                if not mask[ix].any():
                    continue
                opt.zero_grad(set_to_none=True)
                kl(target[ix],pred(lo,train[ix])[0])[mask[ix]].mean().backward()
                opt.step()
                steps+=1
        rows[name]=dict(evaluation=evaluate(),selected=mask.nonzero().tolist(),steps=steps)
    a.out.write_text(json.dumps(dict(seed=a.seed,article_titles=names,train_ids=train.tolist(),eval_ids=test.tolist(),
        source_sha256=hashlib.sha256(a.wiki.read_bytes()).hexdigest(),arms=rows),indent=2)+"\n")


if __name__=="__main__":
    main()
