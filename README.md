# Native NVFP4 LoRA on SM121

This repository implements native NVFP4 projection kernels and iterative FP4-master LoRA for IBM Granite 3.1 3B-A800M Base and Thinking Machines Inkling-2-Mini. Hardware validation used the 6,144-core RTX Spark N1X under ARM64 WSL2. DGX Spark GB10 is a compatibility target.

Inkling's fixed three-pass text backbone stores all 26,070,385,152 learned values in packed NVFP4 masters. After three LoRA rounds, the adapter-free checkpoint scored **1.75759 nats/token** on 15,360 held-out WikiText targets, compared with **1.90349** for the official mixed-format release and **1.97408** before training. It answered **4/8** forced-choice prompts correctly, compared with **5/8** for the release. [Inkling results and timings](results/inkling/RESULTS.md) · [Reproduction commands](INKLING.md)

The fixed-three-pass Inkling trainer reached **315.36 and 315.80 predicted tokens/s** in two independent N1X runs, exceeding five times the original 63.03 native baseline. All 16 update losses and final training state matched the preceding trainer. [Fivefold benchmark, kernel audit and reproduction](results/inkling/FIVEFOLD.md)

Inkling also supports training with packed NVFP4 LoRA A/B weights between optimizer steps. The frozen candidate reduced adapter storage by 71.9% and gained 2.1% and 0.95% in two matched warm-training blocks. Held-out loss increased with live adapters and after merge. BF16 adapters remain the default. [Packed adapter implementation, quality gates and reproduction](results/inkling/PACKED-ADAPTERS.md)

The subsequent Inkling kernel audit measured **63.03 predicted tokens/s** in a five-update replay with compact expert activation and fused row scaling, with all replay losses and final training state matching the controls. [Kernel audit and related implementations](results/inkling/KERNEL-AUDIT.md)

The optional SM121a grouped FP4 kernel raised a matched training replay from **66.70 to 80.57 predicted tokens/s** and reduced time to first token by **2.23–3.11×** on the standalone checkpoint. The audit includes full-update traces, fixed-weight parity, gradient comparisons and a second experiment batching the BF16 LoRA products. [Grouped kernel audit and reproduction](results/inkling/ACTIVE-ROWS.md)

The relative-position backward kernel and revised checkpoint policy reached **91.87 predicted tokens/s** in a later five-update replay, up from **61.43** for its tiled-LoRA control. The final adapter, optimizer and RNG hashes and all development scores matched. [Backward profiles, memory use and commands](results/inkling/BACKWARD.md)

A scalar lookup for capped SwiGLU, smaller saved LoRA activations and checkpointing the residual mixers and message gates reached **111.61 predicted tokens/s** at **70.99 GiB**, up from **92.46** in the fresh control. All five update losses and final adapter, optimizer and RNG hashes matched. A native kernel built all 193 transposed FP4 projection operands in **1.84 s**, down from **46.04 s**, with identical payload and scale bytes. [Step profile, quality comparisons and reproduction](results/inkling/ELEMENTWISE.md)

Ordered routing, trimmed expert LoRA tiles, selective checkpointing and an inverse RMS kernel reached **133.99 predicted tokens/s** at **72.84 GiB**, or **2.13×** the original 63.03 baseline. The fresh control reached **111.42 tokens/s**. All five training losses, final state hashes and development outputs matched. On the standalone checkpoint, ordered routing raised median batch-one prefill from 429 to 470 tokens/s with identical sampled logits. [Routing and normalization measurements](results/inkling/ROUTING.md)

A cuBLAS pointer-array backend for expert LoRA, combined with sink-attention packing and selective residual checkpointing, reached **148.66 and 148.10 predicted tokens/s** in two runs at **78.53 GiB**. The fresh control reached **133.60 tokens/s**. All five updates, final state hashes and development outputs matched. A device-scheduled alternative reached 155.88 tokens/s and increased development loss. [Adapter kernels, training and inference measurements](results/inkling/ADAPTER-KERNELS.md)

## Granite results on RTX Spark N1X

Both runs used Granite 3.1 3B-A800M Base, 786,432 WikiText-103 training targets and 4,096 fixed held-out targets. Native NVFP4 reached **1.65× the steady-state training throughput** of the matched BF16 control. BF16 finished with lower held-out loss by **0.2404 nats/token**.

| Measurement | NVFP4 master | BF16 control |
|---|---:|---:|
| Initial validation perplexity | 14.8810 | 8.2686 |
| Final validation perplexity | 5.9934 | 4.7126 |
| Final validation loss | 1.790655 | 1.550239 |
| Median steady-state training tokens/s | 953.3 | 576.0 |
| Peak PyTorch-allocated GPU memory across rounds | 23.30 GiB | 25.67 GiB |

| Round | FP4 loss before → after merge | BF16 merge loss increase | Adapted FP4 codes changed | FP4 top-8 routing overlap |
|---|---:|---:|---:|---:|
| 1 | 1.76645 → 1.82873 | +0.00235 | 8.92% | 91.33% |
| 2 | 1.77069 → 1.79918 | +0.00035 | 8.90% | 91.82% |
| 3 | 1.76488 → 1.79065 | +0.00112 | 8.88% | 91.99% |

Steady-state throughput includes forward, backward and optimizer work. It takes the median across steps 6–128 of each round. Checkpointing, merging and evaluation are timed outside those steps. The validation figure covers the specified sample; this experiment used one seed. Expert activation scales depend on the routed batch. The peak memory statistic measures PyTorch allocation on the GPU and excludes host and driver allocations.

The separate prepacked 2048³ CUTLASS benchmark measured **259.3 TFLOP/s** for GEMM alone. The Python CUTLASS wrapper measured **159.4 TFLOP/s** at the same shape including scale reordering and dispatch. One actual training backward step issued 193 native base-projection GEMMs, measured with CUDA stream events. The kernel's disassembly contains the block-scaled E2M1 OMMA instruction. LoRA adapter math and small router operations use higher precision.

The strict final reload used only config, tokenizer, and the 1,662,726,641-byte checkpoint. It reproduced the stored loss exactly, retained the tied embedding/head, and loaded zero adapter parameters. The checkpoint contains 3,298,788,864 packed weight values. A fresh process also resumed training at the first round boundary.

[Full paired measurements](results/comparison.json) · [Checkpoint audit](results/checkpoint-verification.json) · [Training-step trace](results/training-step-trace.json) · [Environment and source revisions](results/environment.md)

## Operations and precision

* `gemm(a, b)` consumes two batches of row-major packed E2M1 matrices and computes `a @ b.transpose(-1,-2)`. Each operand supplies uint8 nibble pairs, raw E4M3 scale bytes per 16 contraction elements, and one FP32 scale per matrix. The native CUDA kernel issues the SM121a block-scaled MMA instruction, accumulates in FP32, and writes BF16. It accepts arbitrary row counts, N divisible by 8 and K divisible by 64.
* `Master` stores compact 16×16 weight scales and packed codes. It derives disposable packed transposes for input gradients. Each transpose represents the same values exactly. Activations and incoming gradients use 1×16 scales and round-to-nearest. Routing groups tokens by expert and pads each expert to the maximum local load.
* Attention and expert projections carry rank-16 BF16 adapters during a round. The optimizer keeps BF16 moments and uses temporary FP32 arithmetic. At a merge it adds the scaled adapter product to the decoded base in tiles, recalculates scales, and stochastically rounds to an FP4 master. Embeddings and the output projection share one payload. Norms and routers have packed masters and decode for their small operations.
* Frozen-base LoRA uses native forward and input-gradient products. Adapter gradients use BF16 products. A separate parity test exercises the weight-gradient matrix shape. This is mixed-precision training with FP4 base masters.

## Reproduce

Use Linux ARM64 with CUDA-accessible PyTorch. The tested stack uses Python 3.12, PyTorch 2.11.0+cu128, Transformers 5.23.0, PyArrow 26 and CUDA Toolkit 12.9. Build the architecture-specific binary on the host. Keep the training outputs outside version control.

```bash
bash build.sh
git clone --depth 1 --branch v4.3.5 https://github.com/NVIDIA/cutlass.git assets/cutlass
CUTLASS_DIR="$PWD/assets/cutlass" bash build_cutlass.sh
export NVFP4_BACKEND=hybrid
python test_native.py
python test_routing.py
python bench.py
hf download ibm-granite/granite-3.1-3b-a800m-base --revision d4dd87aa3a6c201bc374851d7d7ff4cf39a0b82a --local-dir assets/model
hf download Salesforce/wikitext --repo-type dataset --revision b08601e04326c79dfdd32d625aee71d232d685c3 --include 'wikitext-103-raw-v1/*.parquet' --local-dir assets/data
data=assets/data/wikitext-103-raw-v1
python train.py --model assets/model --data "$data" --out runs/nvfp4 --microbatch 4 --trace --rounds 1
python train.py --model assets/model --data "$data" --out runs/nvfp4 --microbatch 4 --resume 1
python verify_checkpoint.py --model assets/model --data "$data" --checkpoint runs/nvfp4/round-3.pt
python train.py --model assets/model --data "$data" --out runs/bf16 --bf16 --microbatch 4
python summarize.py runs/nvfp4 runs/bf16
```

The runner sweeps 512, 1,024 and 2,048 tokens per forward/backward microbatch, fixes the optimizer batch at 2,048 tokens and uses the fastest feasible size. For a matched BF16 control pass `--bf16 --microbatch B` using the selected number of 512-token sequences. Both runs use the same sequence order and 4,096 held-out token targets. Three rounds of 128 updates process 786,432 training targets.

Round checkpoints include packed masters and run metadata. Resume at a completed round with `--resume 1` or `--resume 2`. Use `--resume 3` to reconstruct the final model from the config and packed checkpoint and verify held-out loss in a fresh process. No original BF16 weight shards are read in the resume path. The implementation creates zero-delta adapters for training compatibility.

For adapter-free inference, `python load_packed.py assets/model runs/nvfp4/round-3.pt "The capital of France is"` loads the strict packed state and returns the highest-scoring next token.

The hybrid backend dispatches batched experts, wide outputs, and large row counts to CUTLASS. For smaller dense projections it uses the row-major warp kernel. `NVFP4_BACKEND=warp` uses only the standalone CUDA build. `NVFP4_BACKEND=cutlass` exercises CUTLASS for all products. The CUTLASS timings in `results/cutlass-gemm.jsonl` include reordering the input scales.

## Evidence

`results/kernel-parity.jsonl` compares native output against FP32 multiplication of identical decoded operands. `results/gemm.jsonl` contains median CUDA-event timings for prepacked input pairs and the local PyTorch BF16 baseline. Full training also pays for activation quantization, routing, padding, adapter products and the optimizer.

## Sources

* [IBM Granite base checkpoint](https://huggingface.co/ibm-granite/granite-3.1-3b-a800m-base)
* [PTX ISA block-scaled MMA](https://docs.nvidia.com/cuda/parallel-thread-execution/)
* [CUTLASS SM12x operand layouts](https://github.com/NVIDIA/cutlass/blob/main/include/cute/atom/mma_traits_sm120.hpp)
* [Colfax SM12x NVFP4 tutorial](https://research.colfax-intl.com/cutlass-tutorial-nvfp4-blockscaled-gemm-on-nvidia-rtx-pro-blackwell-gpus-sm12x/)
* [SM120 training implementation](https://github.com/xl03-bit/sm120-nvfp4-training)
* [Spark LoRA implementation](https://github.com/NvMayMay/nvfp4-lora-spark)
