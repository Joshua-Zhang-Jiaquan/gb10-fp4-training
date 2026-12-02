"""Qwen dense provisioning pilot using the SM121 frozen-base kernel. GPU qualification required."""
import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import time

import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from weights import BaseProduct, Master  # From the pinned SM121 repository.
from native import trace_launches

PROJECTIONS = {"q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"}


class NativeLoRA(nn.Module):
    def __init__(self, old):
        super().__init__()
        self.master = Master(old.weight.detach()[None])
        self.register_buffer("bias", None if old.bias is None else old.bias.detach())
        params = {"device":old.weight.device,"dtype":torch.float16}
        self.a = nn.Parameter(torch.empty(8,old.in_features,**params))
        self.b = nn.Parameter(torch.zeros(old.out_features,8,**params))
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))

    def forward(self, x):
        flat=x.reshape(1,-1,x.shape[-1]).to(torch.bfloat16)
        base=BaseProduct.apply(flat,self.master).reshape(*x.shape[:-1],self.b.shape[0])
        if self.bias is not None:
            base=base+self.bias
        return base + F.linear(F.linear(x.to(torch.bfloat16),self.a.bfloat16()), self.b.bfloat16())


def prepare(model):
    model.requires_grad_(False)
    names = [name for name,module in model.named_modules()
             if isinstance(module,nn.Linear) and name.split(".")[-1] in PROJECTIONS]
    if len(names) != 7*model.config.num_hidden_layers:
        raise ValueError(f"Unexpected dense Qwen projection inventory: {len(names)}")
    for name in names:
        parent,attr=name.rsplit(".",1)
        target=model.get_submodule(parent)
        setattr(target,attr,NativeLoRA(getattr(target,attr)))
    return names


class Adam:
    """FP16 adapter storage, BF16 moments, transient FP32 math, round-to-nearest writeback."""
    def __init__(self, model):
        self.params=[p for p in model.parameters() if p.requires_grad]
        self.m=[torch.zeros_like(p,dtype=torch.bfloat16) for p in self.params]
        self.v=[torch.zeros_like(p,dtype=torch.bfloat16) for p in self.params]
        self.t=0

    @torch.no_grad()
    def step(self, rate=1e-4):
        self.t+=1
        for p,m,v in zip(self.params,self.m,self.v,strict=True):
            g=p.grad.float()
            if not torch.isfinite(g).all():
                raise FloatingPointError("nonfinite adapter gradient")
            mm=.9*m.float()+.1*g
            vv=.95*v.float()+.05*g.square()
            update=(mm/(1-.9**self.t))/((vv/(1-.95**self.t)).sqrt()+1e-8)
            p.copy_(p.float()-rate*update)
            m.copy_(mm)
            v.copy_(vv)
            p.grad=None


def distribution(logits):
    return logits.float().log_softmax(-1)


def divergence(reference, current):
    return (reference.exp()*(reference-current)).sum(-1)


def logits(model, ids):
    return model(input_ids=ids,use_cache=False).logits


def device_time():
    torch.cuda.synchronize()
    return time.perf_counter()


@torch.inference_mode()
def evaluate(model, held):
    total=0.
    count=0
    for ids in held:
        pred=logits(model,ids[:,:-1])
        total+=F.cross_entropy(pred[0].float(),ids[0,1:],reduction="sum").item()
        count+=ids.numel()-1
    return total/count


def main():
    ap=argparse.ArgumentParser()
    for name in ["model","data","out"]:
        ap.add_argument("--"+name,type=Path,required=True)
    ap.add_argument("--arm",choices=["all","random","hard","precision"],required=True)
    ap.add_argument("--seed",type=int,default=11)
    ap.add_argument("--limit",type=int,default=512)
    ap.add_argument("--length",type=int,default=30)
    ap.add_argument("--epochs",type=int,default=1)
    ap.add_argument("--budget-seconds",type=float,help="Time from start through conversion, scoring and training; repeat full useful updates until cap")
    args=ap.parse_args()
    if min(args.limit,args.length,args.epochs)<1:
        raise ValueError("positive shape/epoch required")
    if torch.cuda.get_device_capability() != (12,1):
        raise RuntimeError("This integration targets the pinned SM121 kernel only")
    args.out.mkdir(parents=True,exist_ok=False)
    records=json.loads(args.data.read_text())
    t0=device_time()
    torch.manual_seed(args.seed)
    tok=AutoTokenizer.from_pretrained(args.model,local_files_only=True)
    source=AutoModelForCausalLM.from_pretrained(args.model,local_files_only=True,
             dtype=torch.bfloat16).to("cuda").eval().requires_grad_(False)
    model=copy.deepcopy(source)
    names=prepare(model)
    optim=Adam(model)
    def encode(text,limit):
        ids=tok(text,add_special_tokens=False,return_tensors="pt").input_ids[:,:limit].to("cuda")
        if ids.shape[1]<2:
            raise ValueError("empty/short example")
        return ids
    prompts=records["prompts"][:args.limit]
    if len(prompts)!=args.limit or set(records["heldout"]) & set(prompts):
        raise ValueError("incomplete or overlapping data")
    train_prefixes=[tuple(tok.encode(t,add_special_tokens=False)[:64]) for t in prompts]
    test_prefixes={tuple(tok.encode(t,add_special_tokens=False)[:64]) for t in records["heldout"]}
    if len(set(train_prefixes))!=len(prompts) or set(train_prefixes)&test_prefixes:
        raise ValueError("overlap after tokenization or truncation")
    held=[encode(text,128) for text in records["heldout"]]
    if not held:
        raise ValueError("empty holdout")
    start_loss=evaluate(model,held)
    setup=device_time()
    pool=[]
    rand_mask=torch.Generator(device="cuda").manual_seed(args.seed+101)
    # A fresh run per arm reproduces the common frozen pool; verify its hash below.
    with torch.no_grad():
        for text in prompts:
            prefix=encode(text,64)
            ids=model.generate(prefix,attention_mask=torch.ones_like(prefix),use_cache=False,
                   do_sample=True,temperature=.8,top_p=.95,max_new_tokens=args.length,
                   pad_token_id=tok.eos_token_id)
            k0=prefix.shape[1]-1
            if args.arm in ("precision","hard"):
                lo=distribution(logits(model,ids[:,:-1])[0,k0:])
            y=ids[0,k0+1:]
            k=len(y) if args.arm=="all" else math.ceil(.1*len(y))
            if args.arm=="precision":
                hi=distribution(logits(source,ids[:,:-1])[0,k0:])
                score=divergence(hi,lo)
            elif args.arm=="hard":
                score=-lo.gather(1,y[:,None])[:,0]
            elif args.arm=="random":
                score=torch.rand(len(y),generator=rand_mask,device="cuda")
            else:
                score=torch.zeros_like(y)
            pos=torch.argsort(score,descending=True,stable=True)[:k].sort().values+k0
            # Persist only token positions. Teacher targets are recomputed for training.
            pool.append((ids.cpu(),pos.cpu()))
    pooled=device_time()
    h=hashlib.sha256()
    for ids,pos in pool:
        h.update(f"{ids.numel()}:".encode())
        h.update(ids.numpy().tobytes())
    trace=[]
    candidates=sum(ids.shape[-1]-min(64,len(tok(text,add_special_tokens=False).input_ids)) for text,(ids,_) in zip(prompts,pool,strict=True))
    opt_start=device_time()
    from contextlib import nullcontext
    steps=selected_total=input_total=0
    epoch=0
    expired=False
    while not expired and (args.budget_seconds is not None or epoch<args.epochs):
        for i,(ids,pos) in enumerate(pool):
            if args.budget_seconds is not None and device_time()-t0>=args.budget_seconds:
                expired=True
                break
            ids,pos=ids.cuda(),pos.cuda()
            with torch.no_grad():
                teacher=distribution(logits(source,ids[:,:-1])[0,pos])
            capture=epoch==0 and i==0
            with trace_launches() if capture else nullcontext() as launches:
                pred=distribution(logits(model,ids[:,:-1])[0,pos])
                divergence(teacher,pred).mean().backward()
                optim.step()
            steps+=1
            selected_total+=len(pos)
            input_total+=ids.numel()-1
            if capture:
                trace=[{"shape":[r["e"],r["m"],r["n"],r["k"]]} if isinstance(r,dict) and all(t in r for t in ("e","m","n","k")) else str(r) for r in launches]
        epoch+=1
    endtrain=device_time()
    del source
    final_loss=evaluate(model,held)
    torch.save(model.state_dict(),args.out/"model.pt")
    tok.save_pretrained(args.out)
    model.config.save_pretrained(args.out)
    scales={name:list(buf.shape) for name,buf in model.named_buffers() if buf.dtype==torch.float32}
    report=dict(arm=args.arm,seed=args.seed,initial_nll=start_loss,final_nll=final_loss,
        pool_hash=h.hexdigest(),selected=selected_total,steps=steps,cap=args.budget_seconds,
        total_input_positions=input_total,unique_selected=sum(len(pos) for _,pos in pool),
        generated_positions=candidates,student_selector_positions=candidates if args.arm in ("precision","hard") else 0,
        source_selector_positions=candidates if args.arm=="precision" else 0,
        projection_names=names,trace=trace,persistent_fp32_buffers=scales,device=torch.cuda.get_device_name(),
        data_sha256=hashlib.sha256(args.data.read_bytes()).hexdigest(),
        seconds=dict(setup_eval=setup-t0,generation_scoring=pooled-setup,updates=endtrain-opt_start,
                     all_including_output=device_time()-t0),peak_gpu_bytes=torch.cuda.max_memory_allocated())
    (args.out/"metrics.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    main()
