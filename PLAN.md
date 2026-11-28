# Granite iterative NVFP4 LoRA on SM121

Use IBM Granite 3.1 3B-A800M Base at revision d4dd87aa3a6c201bc374851d7d7ff4cf39a0b82a. Train on WikiText-103. Every base parameter, including routers, RMSNorm weights and tied embeddings, has a packed NVFP4 master. Keep scale metadata and temporary higher-precision arithmetic. Freeze the base within each round.

1. Verify packed-operand forward, Dgrad and independent Wgrad GEMMs against identical decoded operands on local N1X. Record a training trace and disassembly.
2. Compare 512, 1024 and 2048 tokens per microbatch at 2048 tokens per optimizer step. Benchmark real routing shapes and BF16 controls.
3. Run three rounds of 128 steps, rank 16, alpha 32, learning rate 1e-4. Merge adapters into packed base weights with seeded stochastic rounding and reset adapters and optimizer. Measure held-out loss immediately before and after each merge.
4. Test adapter-free checkpoint reload and restart, measure throughput and peak memory, and audit all weight dtypes. Publish source and verified results to Joshua-Zhang-Jiaquan/gb10-fp4-training after verification. Preserve checkpoints locally. Report the exact hardware.

## Experimental decisions

* CUTLASS scale reordering and dispatch measured 38.26 TFLOP/s versus 25.84 for the warp kernel on the 40×103×1024×1536 expert case. The warp kernel stayed faster for the small 512×1536×1536 dense case. The release uses hybrid dispatch and the selected 2,048-token microbatch.
* The original three-round run failed the strict reload gate. Repeating its final checkpoint on the identical 4,096 tokens yielded losses 1.81050347, 1.80756511 and 1.81017926. Original and reconstructed rotary frequencies were identical. Changing only expert aggregation to a fixed top-k order returned 1.8094740063 three times. Its independent per-expert reference test gave output relative L2 0.0000564 and zero input/router gradient difference for the test fixture.
* Preserve the original checkpoints. Train the fixed-order variant and its matched BF16 control in separate directories. End the FP4 process after round one and resume in a fresh process. Compare final adapter-free reload against the loss saved by the live trainer with the original 1e-5 tolerance.

## Completed checks

Both fixed-order arms finished 384 optimizer updates. The round-one restart reproduced the saved FP4 loss exactly and trained the remaining 256 updates. Final strict adapter-free reload reproduced 1.7906548827886581 exactly. The matched BF16 loss was 1.5502391457557678. The published comparison reports the loss cost of each merge alongside the 1.655× steady-state speedup.
