"""Bounded replay targets. Compressed KL groups all omitted vocabulary entries in one event."""
import torch


def tail_logmass(top_logp):
    mass=top_logp.double().logsumexp(-1,keepdim=True).clamp_max(0)
    return (-torch.expm1(mass)).clamp_min(1e-30).log().float()


@torch.no_grad()
def cache(logp,k):
    if k<=0 or k>=logp.shape[-1]:
        return (logp.detach().to("cpu",torch.bfloat16),None)
    val,idx=logp.topk(k,dim=-1)
    compressed=torch.cat([val,tail_logmass(val)],-1).to("cpu",torch.bfloat16)
    return compressed,idx.to("cpu",torch.int32)


def byte_size(target):
    return sum(t.numel()*t.element_size() for t in target if t is not None)


def replay_kl(target,current):
    frozen,idx=target
    p=frozen.to(current.device,dtype=torch.float32).log_softmax(-1)
    if idx is not None:
        top=current.gather(-1,idx.to(current.device,dtype=torch.long))
        current=torch.cat([top,tail_logmass(top)],-1)
    return (p.exp()*(p-current)).sum(-1)
