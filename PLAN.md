# Granite iterative NVFP4 LoRA on SM121

Use IBM Granite 3.1 3B-A800M Base at revision d4dd87aa3a6c201bc374851d7d7ff4cf39a0b82a. Train on WikiText-103. Every base parameter, including routers, RMSNorm weights and tied embeddings, has a packed NVFP4 master. Keep scale metadata and temporary higher-precision arithmetic. Freeze the base within each round.

1. Verify packed-operand forward, Dgrad and independent Wgrad GEMMs against identical decoded operands on local N1X. Record a training trace and disassembly.
2. Compare 512, 1024 and 2048 tokens per microbatch at 2048 tokens per optimizer step. Benchmark real routing shapes and BF16 controls.
3. Run three rounds of 128 steps, rank 16, alpha 32, learning rate 1e-4. Merge adapters into packed base weights with seeded stochastic rounding and reset adapters and optimizer. Measure held-out loss immediately before and after each merge.
4. Test adapter-free checkpoint reload and restart, measure throughput and peak memory, and audit all weight dtypes. Publish source and verified results to Joshua-Zhang-Jiaquan/gb10-fp4-training after verification. Preserve checkpoints locally. Report the exact hardware.
