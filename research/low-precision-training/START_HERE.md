# Native low-precision adaptation study

Open fp4-study/paper/main.pdf for the five-page frozen manuscript. Its runnable source, raw metrics, data manifests, dependency versions, table generators and kernel-qualification code are in fp4-study/. The two Deep Research reports are linked in fp4-study/AUDIT.md. The file fp4-study.bundle contains the Git history, including the two protocol commits made before running their tests. To restore the history, run git clone fp4-study.bundle working-copy.

## Readiness on 1 December 2026

The manuscript under review was f205830f5aeafac4871734ac730a91c6c6b03930. The final three independent AI reviewers and the meta-reviewer recommended Reject, all with confidence 4/5. The earlier frozen manuscript also received Reject from all readers. See reviews/round-1.md and reviews/round-2.md. These are internal mock reviews. No conference submission or external decision has occurred. The arithmetic in the paper was tested in emulation with CPU BF16 products for the pretrained model. The native Qwen intervention and local continual result are still experiments to run.

## What changed the research question

When both synthetic selectors choose 615 distinct states, high conversion KL beats uniform sampling on unseen states in each fresh world. It also sometimes wins without deduplication. The evidence supports testing whether coverage modifies the effect of KL ranking. In Qwen, the paired document-level contrast against ordinary token difficulty was −0.00038 [−0.00370,+0.00261] nats, compared with a preregistered decision margin of −0.005. Dense supervision improved on hard by 0.00446, less than that margin. Diverse KL minus diversity alone was −0.00074 [−0.00269,+0.00099] in an exploratory comparison. The current evidence favors retaining simple baselines for the hardware study.

## Smallest outstanding experiment

A compatible Blackwell SM121 device with the pinned custom backend and an authorized runner is required for the supplied native implementation. Start with one Qwen prompt and ten generated tokens, record which forward and input-gradient shapes reach the native FP4 kernel, then round-trip the frozen packed base and separate adapter through a fresh process and compare logits. Count FP32 global scales, packed orientations, optimizer buffers, activation workspaces, replay and all transferred bytes. Next, use the prepared 512-article pool, the same generated trajectories, equal supervised positions, and useful updates up to a matched total-time budget. Run the five trusted-data episodes after removing the source model. Predefine the meaningful quality difference using independent dense-recovery headroom. A decision to scale token selection should consider the CPU result and the cost of scoring every candidate.

The release itself has no scheduled or paid jobs.

Clean-checkout verification finished for all three paired document seeds, all three Qwen smoke-test seeds, five synthetic analysis logs, the local episode generator, and all paper table generators. See REPRODUCTION.json for reproduced raw file digests.
