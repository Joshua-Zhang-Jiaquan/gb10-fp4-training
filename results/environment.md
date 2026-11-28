# Reproduction environment

The fixed-order FP4 and BF16 trainers run from Git commit `273ba96796d3e0c43424bb077ed4ca248331512a`. The release adds verification and reporting around that training source. Both use Python 3.12.3, torch 2.11.0+cu128, transformers 5.23.0, accelerate 1.16.0, pyarrow 26.0.1, numpy 2.5.5, safetensors 0.8.0, tokenizers 0.23.3, triton 3.6.0 and huggingface_hub 2.4.0.

GPU: NVIDIA RTX Spark N1X (6144-core), compute capability 12.1, Windows driver 617.69, ARM64 WSL2 Ubuntu 24.04. CUDA compiler 12.9.86, code target `sm_121a`, CUTLASS v4.3.5. The SHA-256 values of the binaries used for the fixed-order runs are:

```text
e05e965eb28451deb313a7410b2c970da332673a180240095736c13d30cafb1c  libcutlass_fp4.so
2f799dab2d79268823e7d4f6beabc99bd87a57488d0b651e7a229a11143ba093  libnvfp4.so
```

Granite checkpoint revision: `d4dd87aa3a6c201bc374851d7d7ff4cf39a0b82a`. WikiText-103-raw-v1 revision: `b08601e04326c79dfdd32d625aee71d232d685c3`. The recipe appends EOS after each nonempty source paragraph. Each arm sees the same 786,432 ordered training targets and the first 4,096 held-out validation targets.

```text
bc37c61db3b08c0ea0fe5df20cef994060ee84801c2c843d920b88d616e1f425  model-00001-of-00002.safetensors
13ea399d25de5d60cef80a58e3c7e490f8b317542e0967735d0d425bcc588369  model-00002-of-00002.safetensors
74da360f23826045b3e6ac6375411fdb15f003030aa74f2596ed08b857cb9212  train-00000-of-00002.parquet
204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c  validation-00000-of-00001.parquet
```

The original exploratory `runs/hybrid` used the older atomic expert reduction. It began with uncommitted source changes. Commit `23ce9fd` captures its implementation after import cleanup and a linker-path update. No exact run-start Git hash was captured for that exploratory run. The fixed-order measurements have their own clean source revision above.
