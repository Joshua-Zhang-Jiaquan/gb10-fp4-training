# Prior-art audit and research decisions

[Full initial source-linked Deep Research report](../reports/prior-art.md) · [Follow-up Deep Research report](../reports/follow-up.md).

## Closest comparisons identified by the first report

| Rank | Primary source / location | Main overlap | Treatment and remaining comparison |
|---|---|---|---|
| 1 | [NVIDIA quantization-aware distillation](https://arxiv.org/abs/2601.20088), [ModelOpt examples/llm_qat](https://github.com/NVIDIA/Model-Optimizer/tree/main/examples/llm_qat) | Source-supervised recovery at NVFP4; real quantized QLoRA support exists in the toolchain. | Dense QAD on the same generated pool. The exact packing, compute, and trainable states depend on the recipe. Runtime and storage from different ModelOpt recipes cannot be combined into one comparator measurement. |
| 2 | [Zheng et al., Right On Q](https://arxiv.org/abs/2610.29378), on-policy distillation and Dynamic KL | Original teacher supervises 2–3-bit student-generated reasoning trajectories. | Match generation, source usage and scoring budgets. OnQ weights next-token candidates; our candidate selector ranks positions. No teacher is available to our local phase. |
| 3 | [Rethinking Selective Knowledge Distillation](https://arxiv.org/abs/2602.01395), SE-KD position selection | Student entropy already selects KD positions. | Include a single-student-pass entropy comparator. Equal numbers of retained positions need not imply equal teacher or student scoring cost. |
| 4 | [ReQAT, ICML 2026](https://proceedings.mlr.press/v306/lee26an.html), TAQ and Selective Entropy Minimization, [authors' code](https://github.com/aiha-lab/ReQAT) | FP4 errors concentrate at some low-entropy decisions; trace-aligned reasoning QAT and selective entropy objective. | Compare low-entropy/symbolic masks on reasoning data. W4A4KV4 deployment evidence alone does not establish native backward arithmetic. |
| 5 | [MIR](https://arxiv.org/abs/1908.04742), prospective damage after a virtual update; [DER](https://arxiv.org/abs/2004.07211), replay of stored logits | Interference-aware retrieval and bounded soft-target replay are established individually. | Our exercised policy measures accumulated drift against cached predictions. True MIR needs a virtual update or validated first-order approximation. Equal-byte baselines and three-way fact evaluation are essential. |

PACT is a particularly close **systems** comparison: [paper](https://arxiv.org/abs/2610.25048). It forecloses a general novelty claim for consumer native NVFP4 data-flow LoRA. The supplied pinned SM121 kernel is also prior infrastructure. For additional counterexamples including Rho-1, SelecTKD, CFT, MemFT, K-Merge, Quartet II, and Scale-QLoRA see the full source-linked matrix in the first report.

## What the two passes changed

1. Self-generated recovery already exists. The research question is whether precision-sensitive positions improve recovery on independent contexts at a matched supervision and total-time budget. A positive advantage is an empirical question.
2. Precision divergence is a score, distinct from a gradient's usefulness or novelty. Difficulty deciles control ordinary observed-token loss. Check how many different contexts the selected positions cover. Truncating extreme scores and diversifying in hidden space test different explanations. We ran both controls and archived every seed.
3. Local learning must distinguish new acquisition, correction, and retention of still-valid information. Retire superseded entries using trusted version metadata. Retrospective cached KL and prospective MIR have different compute requirements. The separate toy stream is a functional check.
4. Full-vocabulary BF16 logits cost two bytes per vocabulary entry per cached position before keys, labels and metadata. A top-k cache with 32-bit indices, BF16 scores and one BF16 tail-mass scalar costs roughly 6k+2 bytes per position before overhead. Aggregate the student tail into the same event before computing KL. Measure the storage–retention curve; accuracy equivalence has not been demonstrated.
5. Sign off native performance only after role-specific kernel/SASS traces and a fresh-process artifact reload. List per-tensor FP32 global scales as an explicit exception to the strict target. Charge both packed layouts, activation scales, replay and adapter state. Existing 6,144-core RTX Spark N1X measurements on Granite are separate from this Qwen study.
