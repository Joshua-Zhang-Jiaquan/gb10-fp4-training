# Token-selective low-precision training

[Paper (PDF)](fp4-study/paper/main.pdf) · [Training and reproduction commands](fp4-study/README.md) · [Run logs](fp4-study/runs/) · [Research plan](planning/research-plan.md)

The frozen Qwen experiments test whether quantization-induced changes in token probabilities identify useful positions for low-rank adaptation. CPU runs on 32 held-out WikiText articles found a mean difference of −0.00038 nats per position for diverse high-KL selection versus hard-token selection, with a paired 95% interval of [−0.00370, +0.00261]. The native Qwen training and teacher-free continual-learning implementations await hardware validation.

- [Native provisioning](fp4-study/native_pilot.py), [local continual updates](fp4-study/local_update.py), and [bounded replay targets](fp4-study/replay_targets.py)
- [Prior-art report](reports/prior-art.md), [follow-up report](reports/follow-up.md), and [source-linked audit summary](fp4-study/AUDIT.md)
- [Experimental protocols and data manifests](fp4-study/evidence/), [raw-run checksums](RUN_CHECKSUMS.sha256), and [clean-checkout verification](REPRODUCTION.json)
- [Review rounds](reviews/), [goal prompt](planning/goal-prompt.md), and [release notes](START_HERE.md)

Run the documented research commands from the `fp4-study/` directory. The included Git bundle preserves the research history and protocol commits from before the runs.
