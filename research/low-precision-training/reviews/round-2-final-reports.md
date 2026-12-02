# Round 2, final reviewer reports

## Methods reviewer

**Recommendation: Reject. Confidence: 4/5.** The paper establishes a reproducible counterexample to selecting tokens solely by conversion KL. In three fresh synthetic worlds, high-KL selection beats random selection once both cover 615 distinct states. The strongest objection is that this finding depends on exact knowledge of the generator’s states. The paper does not yet show when conversion KL adds value to a coverage rule that can be used on language models.

| Criterion | Assessment |
|---|---|
| Originality | The reversal under exact coverage is the clearest contribution. Combining conversion KL with farthest-first selection adds modest methodological novelty. |
| Significance | The result matters for the controlled order-two generator. Its implications for selecting training tokens on pretrained models remain uncertain. |
| Technical soundness | Shared initializations and candidate pools, prospectively frozen comparisons, and paired document-level resampling support the stated comparisons. |
| Experimental support | The language-model test uses one checkpoint, 16 training articles, 32 evaluation articles, one selection density, and at most eight updates. The synthetic approximate-coverage experiment lacks a diversity-only arm using an equally sized random candidate pool. |
| Clarity | The manuscript states its limits clearly. The separate continual-learning experiment and prospective native-hardware work dilute the central question. |
| Reproducibility | The pinned inputs, code, raw per-document results, and protocol commits allow independent checks. I reproduced the primary interval from the archived outputs without retraining. |

The predeclared Qwen comparison against hard-token selection yielded **−0.00038 nats per position**, with a paired 95% interval of **[−0.00370, +0.00261]**. The interval excludes the proposed 0.005-nat advantage under the tested conditions. A secondary calculation from the same logs compared diverse high-KL selection directly with diversity alone. The difference was **−0.00074 [−0.00269, +0.00099]**. Both arms took eight updates.

**What would change my verdict:** An independent test that measures the incremental effect of KL ranking at matched coverage across models, selection densities, and training durations could establish either a useful advantage or a generalizable negative finding. A narrower mechanism paper could also succeed by predicting the reversal from measured redundancy in update directions and testing that prediction in held-out settings.

## Experimental reviewer

**Recommendation: Reject · Confidence: 4/5.** I reviewed commit `f205830f5aeafac4871734ac730a91c6c6b03930`. The narrow synthetic result is credible. The broader question of when coverage changes which tokens are most useful remains unresolved.

**Strongest objection.** The fresh-world results support a different interpretation from the reversal observed during development. On unseen states, unrestricted high-divergence selection already beats unrestricted random selection in all three fresh worlds. Deduplication increases that advantage in every world. On all rollout positions, unrestricted high-divergence selection wins in two of the three fresh worlds, compared with zero of three development worlds. Reporting these comparisons together would clarify what replicated.

**Originality and significance.** Separating quantization sensitivity from repeated-context coverage is a worthwhile question. Exact pair identities make the synthetic model particularly informative. The contribution remains modest because the confirmed effect comes from one generator at one selection density, and its transfer to a pretrained model is uncertain.

**Technical soundness and experimental support.** I independently recomputed the primary WikiText result from the per-document records. Diverse high-divergence selection minus hard-token selection was **−0.00038 nats per position**, with a paired 95% interval of **[−0.00370, +0.00261]**. This supports the authors’ decision under their prespecified 0.005-nat threshold. For context, even dense supervision improved on hard-token selection by only 0.00446 nats. The interval conditions on three seeds and a fixed 16-document training pool. It leaves uncertainty about smaller effects and sensitivity to the training sample.

**Clarity and reproducibility.** The manuscript distinguishes weight-rounding emulation from native FP4 and identifies the evaluation unit. The protocol commits precede the results. The released positions, per-document losses, and table-generation code make the central numerical comparison auditable. All four reference unit tests passed. I checked the archived outcomes without rerunning model training.

**What would change my verdict.** A paired test crossing ranking and deduplication across multiple repetition rates and selection densities would establish when coverage changes the ordering. For the language-model result, independently sampled adaptation sets, longer training, and a practical margin calibrated against attainable dense recovery could establish either a transferable advantage or an informative null.

## Systems and reproducibility reviewer

**Reject, confidence 4/5.** The strongest result is the reversal in token-selection performance after enforcing distinct contexts. It reproduces on three fresh synthetic worlds, but all three use the same order-two generator, model, and selection density. In the preregistered Qwen test, diverse high-KL selection improved on hard-token selection by only 0.00038 nats per position. The paired 95% interval for diverse high-KL minus hard was [−0.00370, +0.00261], excluding the declared 0.005-nat advantage under these conditions. Dense supervision achieved the lowest mean KL, 0.11301 versus 0.11709 for diverse high-KL.

The controlled reversal is a modest original contribution. The paper describes the experiments clearly, and the evidence supports its narrow conclusions. Reproducibility is a strength. In a separate export of the frozen revision, all four unit tests passed, the fresh-world confirmation output reproduced byte for byte, and the archived document-level records regenerated the reported primary contrast and interval.

What limits significance is the gap between 16 supervised positions per sparse Qwen run and a practically useful adaptation regime. The experiments also leave native execution, total scoring and training time, memory use, and teacher-free continual learning on Qwen unmeasured. A larger locked transfer study across densities or domains could change my verdict by establishing where coverage helps or where its benefit is negligible. A native systems contribution would additionally need verified forward and input-gradient kernels, a matched-time comparison, memory measurements, and a fresh-process reload followed by teacher-free updates.

## Independent meta-review

**Reject, confidence 4/5.** The strongest contribution is the exact-state synthetic experiment. Across three fresh worlds, selecting high-divergence states outperformed uniform sampling when both selectors covered 615 distinct states. High divergence already helped on unseen states in those worlds before deduplication, so the evidence supports an amplified advantage under the coverage constraint.

The strongest objection is that the study does not establish a transferable benefit from ranking by conversion KL. On held-out WikiText documents, diverse high-KL selection improved on hard-token selection by 0.00038 nats per position. The paired interval for the signed contrast, [−0.00370, +0.00261], excludes the prespecified −0.005 benefit. Even dense supervision improved on hard-token selection by only 0.00446 nats, limiting what this adaptation regime could reveal.

Originality and significance are modest. The controlled comparisons are technically sound, clearly reported, and reproducible for the CPU experiments. Experimental support is strong for the narrow synthetic finding and weak for transfer, native performance, and pretrained continual learning.

A decision-changing result would isolate the added value of conversion KL against diversity-only and hard-token selection across independent pretrained workloads, with supervision densities and update budgets chosen to give the test measurable headroom. Native measurements and a pretrained continual run would be needed to support those respective claims.
