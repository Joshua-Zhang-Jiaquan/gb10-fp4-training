"""CPU functional check of retained mass, cache size and differentiability."""
import torch
from replay_targets import byte_size, cache, replay_kl


if __name__=="__main__":
    torch.manual_seed(11)
    old=torch.randn(2,96).log_softmax(-1)
    logits=torch.randn_like(old,requires_grad=True)
    new=logits.log_softmax(-1)
    full=cache(old,0)
    compressed=cache(old,5)
    assert byte_size(full)==2*2*96 and byte_size(compressed)==2*(5*6+2)
    d=replay_kl(compressed,new)
    assert (d>=0).all() and (d<=replay_kl(full,new)+1e-2).all()
    assert (replay_kl(compressed,old).abs()<1e-4).all()
    d.mean().backward()
    assert torch.isfinite(logits.grad).all() and logits.grad.abs().sum()>0
    print("Full and top-k+tail replay checks passed.")
