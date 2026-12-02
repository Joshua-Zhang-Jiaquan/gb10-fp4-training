"""Development-only Qwen weight-rounding and four-arm rank-8 adapter experiment."""
import argparse
import copy
import hashlib
import json
from pathlib import Path

import torch
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer

TRAIN = ["A compass needle points towards the", "While testing a new sorting algorithm the engineer",
         "At the end of the chapter the author", "To measure the speed of sound we",
         "Every autumn the birds migrate to", "A reliable database backup should include",
         "The wooden bridge over the river", "If a triangular prism is illuminated"]
DEV = ["The pianist began rehearsing the final", "When stored in a cool dry place the",
       "According to the train timetable the", "To calculate the average rainfall first",
       "After the observatory closed the astronomer", "A broken link in the bicycle chain",
       "When the temperature reaches its boiling point", "The archaeologists carefully recorded each"]
NAMES = {"q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"}


class Adapter(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base
        self.a = nn.Linear(base.in_features,8,bias=False,dtype=torch.float32)
        self.b = nn.Linear(8,base.out_features,bias=False,dtype=torch.float32)
        nn.init.zeros_(self.b.weight)

    def forward(self,x):
        return self.base(x) + self.b(self.a(x.float())).to(x.dtype)


@torch.no_grad()
def convert(model):
    levels=torch.tensor([0,.5,1,1.5,2,3,4,6])
    mid=(levels[1:]+levels[:-1])/2
    for name,layer in list(model.named_modules()):
        if name.split(".")[-1] not in NAMES:
            continue
        w=layer.weight
        # Each set of 16 consecutive input weights has its own FP32 reference scale.
        for chunk in w.split(128):
            old=chunk.float().reshape(-1,16)
            scale=old.abs().amax(-1,keepdim=True)/6
            mag=old.abs()/scale.clamp_min(1e-30)
            code=torch.bucketize(mag,mid)
            for i in (1,3,5):
                code+=(mag==mid[i]).long()
            chunk.copy_((old.sign()*levels[code]*scale).reshape_as(chunk))
        parent,attr=name.rsplit(".",1)
        setattr(model.get_submodule(parent),attr,Adapter(layer))


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--model",required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--seed",type=int,default=11)
    args=ap.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    tok=AutoTokenizer.from_pretrained(args.model,local_files_only=True)
    tok.padding_side="left"
    tok.pad_token=tok.eos_token
    hi=AutoModelForCausalLM.from_pretrained(args.model,dtype=torch.bfloat16,local_files_only=True).eval().requires_grad_(False)
    lo=copy.deepcopy(hi)
    convert(lo)
    steps=10
    def build(prompts):
        inp=tok(prompts,padding=True,return_tensors="pt")
        with torch.no_grad():
            ids=lo.generate(**inp,do_sample=True,temperature=.8,top_p=.95,min_new_tokens=steps,
                            max_new_tokens=steps,pad_token_id=tok.pad_token_id,use_cache=True)
        width=inp.input_ids.shape[1]
        mask=torch.cat([inp.attention_mask,torch.ones(len(prompts),steps,dtype=torch.long)],1)
        return ids,mask,width
    train,dev=build(TRAIN),build(DEV)
    def pred(model,batch):
        ids,mask,width=batch
        pos=(mask.cumsum(1)-1).clamp_min(0)
        return model(input_ids=ids[:,:-1],attention_mask=mask[:,:-1],position_ids=pos[:,:-1],
                     use_cache=False).logits[:,width-1:].float().log_softmax(-1)
    def kl(ref,x):
        return (ref.exp()*(ref-x)).sum(-1)
    with torch.no_grad():
        targets=pred(hi,train)
        eval_targets=pred(hi,dev)
        del hi
        start=pred(lo,train)
        sensitivity=kl(targets,start)
        hard=-start.gather(-1,train[0][:,-steps:,None]).squeeze(-1)
        initial=kl(eval_targets,pred(lo,dev)).mean().item()
    params=[p for p in lo.parameters() if p.requires_grad]
    orig=[p.detach().clone() for p in params]
    random=torch.rand(hard.shape,generator=torch.Generator().manual_seed(args.seed+101))
    results={}
    for arm,score in [('all',None),('random',random),('hard',hard),('precision',sensitivity)]:
        with torch.no_grad():
            for p,o in zip(params,orig,strict=True):
                p.copy_(o)
        optim=torch.optim.AdamW(params,lr=1e-4,weight_decay=0)
        pick=torch.ones_like(hard,dtype=torch.bool) if score is None else torch.zeros_like(hard,dtype=torch.bool)
        if score is not None:
            pick.scatter_(1,score.argmax(-1,keepdim=True),True)
        for _ in range(2):
            optim.zero_grad(set_to_none=True)
            kl(targets,pred(lo,train))[pick].mean().backward()
            optim.step()
        with torch.no_grad():
            val=kl(eval_targets,pred(lo,dev))
        results[arm]=dict(selected=pick.nonzero().tolist(),heldout_kl=val.mean().item(),per_prompt=val.mean(-1).tolist())
    payload=dict(seed=args.seed,format="weight-only E2M1 real block scales, decoded BF16 products, FP32 rank-8 adapter",
        source="Qwen/Qwen2.5-0.5B@060db6499f32faf8b98477b0a26969ef7d8b9987",updates=2,
        train_ids=train[0].tolist(),dev_ids=dev[0].tolist(),pool_hash=hashlib.sha256(train[0].numpy().tobytes()).hexdigest(),
        initial_heldout_kl=initial,arms=results)
    args.out.write_text(json.dumps(payload,indent=2)+"\n")
    print(initial,{k:r["heldout_kl"] for k,r in results.items()},flush=True)


if __name__=="__main__":
    main()
