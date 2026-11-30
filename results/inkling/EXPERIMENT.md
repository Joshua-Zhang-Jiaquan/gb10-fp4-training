# Inkling experiments on the N1X

The quality reference uses the published mixed checkpoint at revision `c9d028302cd0f035fdf8e7e91f089a4ce94d2195`. The primary text model uses the fixed three-pass loop. The following measurements preceded full-model training.

| Question | Experiment | Observation and decision |
| --- | --- | --- |
| Are shared physical adapters updated from all three passes? | Compare a shared adapter with three explicitly unrolled copies on the reduced-width, 24-layer graph. | Relative L2 difference was 0.00230 for A and 0.00223 for B. Keep a single adapter on each physical projection. [Graph checks](reduced-width-tests.json) |
| Does cached decoding handle the sliding window? | Compare cached and recomputed outputs across position 1,024 on the reduced-width graph. | Relative logit L2 difference was 0.00478. Retain the official cache management. [Graph checks](reduced-width-tests.json) |
| Can sparse decode avoid expert padding? | Compare padded dispatch and an indexed native kernel on released layer 0, identical synthetic hidden states and routes, five warmups and 20 repeats. | Median batch-one layer time fell from 9.54 ms to 0.71 ms, with equal outputs. Use indexed dispatch for up to four decode tokens. [Per-trial measurements](release-layer-zero-benchmark.json) |
| Can the mixed checkpoint be decoded faithfully? | Independently decode gate/up and down matrices from three experts in each of layers 0 and 20. Exercise both compiled GEMM directions against decoded operands. | Sampled decoded values matched Transformers given the original scale dtypes. MXFP8 decoding required NVRTC 12.9.86 on this device. [Layer 0](release-layer-zero-import.json) · [Layer 20](release-layer-20-import.json) |
| Does the reference loader preserve the released scale precision? | Reproduce the generic Transformers BF16 source cast on physical layer 0, expert 0's down projection. Repeat with FP32 scale metadata. | The generic cast changed 1,066,476 of 2,654,208 decoded BF16 values. Restoring source metadata reduced the difference count to zero. Apply this correction to reference evaluation. [Counts](reference-scale-precision.json) |
| Does a fresh process reproduce the next update? | Save after update one, then compare update two on reduced-width models with 2,048 predicted positions per update. | All 288 adapter tensors, optimizer state and CUDA RNG matched exactly. Keep the same verification in the first full training round. [Resume check](reduced-resume.json) |
| Which block scales should the initial merge use? | Add seeded synthetic rank-16 updates to one real projection and compare refitted and preserved scales. | At 1% relative update norm, relative merge error was 0.04532 with refitting and 0.04556 with preservation. Start with refitting. Use development loss to judge trained merges. [Scale probe](merge-scale-probe.json) |

## Full release baseline

The verified 19,526,019,168-byte shard loaded on the N1X in 176.46 seconds with the optional single-allocation Transformers warmup disabled. That warmup attempted to reserve 49.19 GiB at once and failed on WDDM. For subsequent measurements the GPU was reserved for the WSL experiment. The official mixed weights scored 1.896557 nats per predicted token on 15,360 development targets from 30 documents. Five of eight two-choice prompts were correct. [Document losses, prompt margins and sampled logit hash](full/official/dev.json)

The table gives medians of three synchronized trials for 128 generated tokens per sequence. Decode throughput counts tokens across the batch. [Individual trials and peak allocations](full/official/inference.json)

| Batch | Prompt tokens | First token, s | Prefill, tokens/s | Decode, tokens/s | Request, s |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 512 | 11.80 | 43.40 | 1.14 | 123.30 |
| 1 | 2,048 | 20.91 | 97.94 | 1.12 | 134.34 |
| 2 | 512 | 14.23 | 71.98 | 1.21 | 223.69 |
| 2 | 2,048 | 30.79 | 133.01 | 1.20 | 242.44 |

## Conversion stages

Each row compares development loss with the preceding stage on the same 30 documents. Positive changes indicate higher loss. Intervals use 5,000 paired document bootstrap draws.

| Stage | Nats/target | Change | 95% interval | Prompts correct |
| --- | ---: | ---: | --- | ---: |
| Published mixed reference | 1.896557 | — | — | 5/8 |
| Released NVFP4 experts, native compute | 1.899884 | +0.003327 | [−0.000097, +0.006811] | 6/8 |
| Final four expert layers from MXFP8 | 1.905331 | +0.005447 | [+0.003992, +0.006927] | 7/8 |
| Attention projections | 1.912007 | +0.006677 | [+0.002520, +0.011138] | 7/8 |
| Output vocabulary projection | 1.919180 | +0.007173 | [+0.005207, +0.009080] | 7/8 |
| Token embeddings and embedding normalization | 1.921242 | +0.002062 | [−0.002003, +0.005765] | 5/8 |
| Expert routing parameters | 1.921484 | +0.000242 | [−0.004712, +0.005124] | 6/8 |
| Recurrent loop controls | 1.926353 | +0.004869 | [−0.000547, +0.010121] | 4/8 |
| Remaining learned text values | 1.959714 | +0.033361 | [+0.026269, +0.040706] | 7/8 |

Importing and checking layers 0–19 took 147.96 seconds. All 20,384,317,440 expert values decoded to the same BF16 values as the release reference. The stage changes the execution of those matrices, including activation quantization. [Development results](full/release_nvfp4/dev.json)

A separate process reconstructed all 24,461,180,928 released NVFP4 and MXFP8 expert values and installed them in the original BF16 computation graph. All 400,116 logits at positions 0 and 511 of the development sentinel matched the saved release logits, with maximum absolute difference zero. [Full-model import check](full/import-logits.json)

The untrained checkpoint increased development loss by 0.063157 nats/token relative to the release, with a paired 95% interval of 0.055489 to 0.070855. The final group of weights had the largest marginal effect. The eight prompt scores fluctuated across stages. [Cumulative conversion change](full/initial-conversion-quality.json) · [Stage timings and marginal changes](full/preparation.jsonl)

The 693 physical masters contain 13,035,192,576 code bytes and 1,629,426,228 scale bytes. The standalone directory occupies 14,691,687,951 bytes including file and tokenizer overhead. Its atomic save took 29.50 seconds. [Coverage](full/initial-coverage.json)

## Packed checkpoint verification and optimization

A fresh process loaded the initial checkpoint in 8.43 seconds and reproduced every development document loss, prompt score and sampled logit. This was a warm filesystem load. [Reload measurements](full/reload-initial/dev.json)

The CPU operator trace showed repeated casts and copies when expanding packed controls. The original decoder made a device lookup table for each call. A fused CUDA kernel applies both scales and writes the target dtype in one pass. It reproduced all 38,797,824 checked control values and all 400,116 sampled logits. On the full checkpoint, with a 512-token input and 16 generated tokens, median decode rose from 1.18 to 3.12 tokens/s and median request latency fell from 18.87 to 10.31 seconds. Each implementation ran three times, alternating order. Use the fused decoder by default. [Paired trials and exactness checks](full/unpack-comparison.json)

The instrumented full model issued 765 native projection calls in a 64-position training update and 770 for a 64-position prefill plus one cached decode. The training native wrappers occupied 1,031 ms of an 11,119 ms profiled stream span. Inference wrappers occupied 619 ms of 6,697 ms. Separately, CUDA events attributed 758 ms of self time to higher-precision matrix operators during training and 357 ms during inference. Cast and copy operators accounted for 1,267 ms and 1,085 ms respectively. These are instrumented stream intervals and include dispatch gaps. The wrapper and operator measurements can overlap. The local CUPTI probes returned no device kernel timestamps. [Timing basis and operator groups](full/profiles/summary.json) · [Training trace](full/profiles/train.chrome.json.gz) · [Inference trace](full/profiles/inference.chrome.json.gz)

The indexed expert kernel also improved full-model generation with the unpack implementation fixed. With one 512-token input and 128 generated tokens, median decode rose from 2.36 to 4.40 tokens/s. All 1,800,522 teacher-forced logits at nine cached positions were identical. [Same-checkpoint decode trials](full/decode-optimization.json)

A training-row probe found that padded expert batches contained 3.16 to 16.00 times as many rows as routed assignments. Applying SwiGLU only to active rows accelerated the measured forward and backward of three real expert modules by 1.29×, 1.42× and 1.51×. Outputs and all checked gradients matched exactly. The setting remains optional. [Per-layer timing and gradient comparisons](full/expert-activation.json)

## First training round

The fastest measured native configuration used microbatch four with gradient checkpointing. Its median probe step took 49.89 s. One update covered 2,048 predicted positions. Fresh rank-16 adapters had 406,142,976 parameters spread over 192 modules and 6,288 physical matrices. The 128-update round took 7,132.96 s including load, evaluation and writes. Updates 3–128 averaged 40.30 tokens/s. Merge took 103.42 s and the standalone save took 28.26 s. [Microbatch selection](full/batch-selection.json) · [Updates and timing](full/round-1/updates.jsonl)

Development loss moved from 1.959714 to 1.754887 with the live adapter and to 1.758269 after merge and reload. The adapter gain was 0.204827 nats/token, the merge cost was 0.003382 and the retained gain was 0.201444 (paired 95% interval 0.183074 to 0.220366). The live and merged states answered 5/8 and 6/8 prompts respectively. A fresh process reproduced the second update, optimizer digest and CUDA RNG. The retained gain justified rounds two and three with unchanged learning and merge settings. [Paired development comparisons](full/round-1/quality-changes.json) · [Next-update parity](full/round-1/resume-verification.json) · [Fresh reload](full/reload-1/dev.json)

At matched microbatch two, native training delivered 38.88 predicted tokens/s against 20.90 for cached BF16, or 1.86×. Both used the same packed weights, quantized input convention, training rows and checkpointing. Native and BF16 peaked at 40.44 and 62.65 GiB allocated. The separate microbatch-two native selection probe ran slower than the subsequent matched run. Keep the individual trials with the comparison. [Matched training](full/training-comparison.json) · [Allocation failures](full/training-trials/oom.json)

The initial packed checkpoint loaded in 7.75 s after an eviction hint and in 6.05 s on the second process. The corresponding release loads took 157.91 s and 149.34 s. The source was on Windows NTFS through WSL and includes the vision tower. The packed text checkpoint was on ext4. These timings include backend, representation and storage differences. [Packed cold load](full/load-initial/cold.json) · [Packed warm load](full/load-initial/warm.json) · [Release cold load](full/load-official/cold.json) · [Release warm load](full/load-official/warm.json)

## Later rounds and selection

Round two tested whether new adapters on the preceding packed checkpoint could improve it. Development loss fell by 0.010804 nats/token before the merge. The merge cost 0.005303, leaving a 0.005501 gain with a paired interval spanning zero. Round three retained a further 0.008667 nats/token (95% interval 0.003112 to 0.014443). Each freshly loaded checkpoint reproduced the pre-save document losses, prompt scores and sampled logits. [Round-two development changes](full/round-2/quality-changes.json) · [Round-three changes](full/round-3/quality-changes.json)

Round three had the lowest reloaded development loss. That decision was recorded before scoring any candidate on the held-out test articles. The selected model reached 1.757590 test nats/token with 4/8 prompts correct. The mixed reference reached 1.903494 with 5/8 prompts correct. Lower corpus loss and the change in prompt accuracy point in different directions. [Recorded selection](full/final-selection.json) · [Complete quality, speed and infrastructure measurements](RESULTS.md)
