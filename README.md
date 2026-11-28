# Native NVFP4 LoRA on SM121

This repository implements an NVFP4 matrix product and a reproducible iterative LoRA experiment for IBM Granite 3.1 3B-A800M Base. Hardware validation targets the 6,144-core RTX Spark N1X under ARM64 WSL2. DGX Spark GB10 is a compatibility target.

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
