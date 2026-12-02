# Original frozen submission, final reviewer reports

## Methods

**Recommendation: Reject. Confidence: 4/5.** I reviewed revision `c11a48454a5e4c0cca8794440a9137d60774ba51`. Its strongest result is a credible counterexample. At a fixed budget of 615 synthetic positions, selecting the largest conversion KL yielded worse held-out KL than random selection in all three seeds. The ordering persisted after matching target-loss deciles. The evidence supports that observation, but gives little guidance on when it transfers.

**Strongest objection.** The paper asks about recovery on disjoint contexts. I reconstructed the seeded synthetic rollouts and found that 89.4%, 89.4%, and 90.5% of evaluation positions had an exact input feature already present in the candidate training pool. In this order-two model, the initial pairs are disjoint, but later pairs determine the entire prediction. The 615 high-KL selections covered only 156, 110, and 119 distinct features, respectively, compared with 386, 393, and 402 for random selection. This makes repeated supervision on a narrow set of contexts a concrete alternative explanation. The loss-decile control leaves that explanation open. These counts are my diagnostics on the frozen code.

| Criterion | Assessment |
|---|---|
| Originality | Using conversion-induced KL to test which token positions support low-rank recovery is a focused empirical question. The broader selective-distillation idea and student-entropy selector already have direct precedent. |
| Significance | The negative result matters for this setup. Its practical reach depends on whether the effect survives control for context coverage and appears on realistic text. |
| Technical soundness | Paired initialization, trajectories, update order, and sparse supervision counts make the within-seed comparisons interpretable. The synthetic split weakens the interpretation as transfer to unseen contexts. |
| Experimental support | Qwen uses eight fixed evaluation prompts, ten positions per prompt, and two updates. Dense supervision wins all three seeds while using ten times as many positions. High KL beats random once. The separate replay task supplies no evidence about combining the selectors in a pretrained model. |
| Clarity | The paper explains the distinction between emulated weight rounding and native execution, and labels the pretrained experiment as exploratory. The phrase “disjoint contexts” deserves the same precision. |
| Reproducibility | Pinned checkpoint, sampled IDs, selected indices, per-prompt KL, seeds, and table-generation code make the comparisons auditable. I reconstructed the synthetic rollouts and inspected the Qwen logs. I did not independently rerun Qwen. |

**What would change my verdict.** I would reconsider with a coverage-matched synthetic experiment reporting KL separately for seen and unseen realized pairs, followed by a locked pretrained evaluation on document-disjoint text. That evaluation should compare random, target loss, student entropy, and conversion KL at matched token budgets, include paired document-level uncertainty, and establish whether the ranking persists across training duration and selection density. A well-supported negative result would be sufficient. Native profiling and matched total time would become necessary if the paper also claimed deployment efficiency.

## Experimental rigor

**Recommendation: Reject. Confidence: 4/5.** The paper establishes a reproducible counterexample to always selecting the tokens most affected by quantization. It leaves its more consequential question unresolved: which tokens help a model recover on new contexts?

The strongest objection is the synthetic evaluation split. The model represents a context using only its last two tokens. Although the initial token pairs are disjoint, I reproduced the runs and found that 89–90% of evaluation positions have exactly the same feature vector as a training candidate. At the same budget of 615 positions, precision selection covers 110–156 distinct pairs, compared with 386–402 for random selection. The reported aggregate KL favors random in all three seeds. In a post hoc check restricted to genuinely unseen pairs, precision selection had lower KL in seeds 11 and 23 and higher KL in seed 37. This small subset supports neither selector as a general winner. It shows that the distinction between familiar and unseen contexts matters to the paper’s interpretation.

The Qwen experiment uses sensible paired controls and preserves the sampled tokens, selected indices, and per-prompt losses. However, it reuses the same eight evaluation prompts across seeds and performs two optimizer updates. Precision selection beats random in one seed. Dense supervision wins all three while receiving ten times the target positions. The separate replay experiment reaches 100% new and revised accuracy under every policy in the final episode, offering limited discrimination among methods. The manuscript describes these limitations clearly.

The question has practical significance, and the artifact makes the numerical results unusually easy to audit. The contribution’s originality and experimental support are too limited for acceptance in this version. I would reconsider with a predeclared test on unseen effective contexts, a coverage-matched synthetic control, and a pretrained comparison on independently held-out documents or prompt families. Paired uncertainty across documents, multiple supervision densities, and longer training would establish whether the ordering is stable enough to guide token selection.

## Systems and reproducibility

**Recommendation: Reject. Confidence: 5/5.** I reviewed revision `c11a48454a5e4c0cca8794440a9137d60774ba51`. The synthetic results are reproducible, but the evidence for transfer to unseen contexts is weak. The native implementation has no measured systems result.

**Strongest objection.** In the synthetic model, each prediction depends entirely on the preceding token pair. Across seeds, 89.4–90.5% of evaluation positions reuse a feature vector from the training pool. The paper acknowledges that prefixes can recur, but the frequency matters. I reran the released training code and restricted evaluation to positions whose feature vectors were absent from the entire candidate pool. On this exploratory subset, precision selection beats random in two seeds. The difficulty-matched control also reverses in those two seeds.

| Seed | Unseen evaluation positions | Random KL | Precision KL |
|---|---:|---:|---:|
| 11 | 325 of 3,072 | 0.005979 | 0.005954 |
| 23 | 326 of 3,072 | 0.006972 | 0.006431 |
| 37 | 292 of 3,072 | 0.006663 | 0.007017 |

This preserves the paper’s finding on fresh rollouts from the same distribution. It changes what that finding supports about generalization to unseen states.

| Criterion | Assessment |
|---|---|
| Originality | Testing whether conversion KL ranks transferable supervision is a focused contribution. The implemented selectors and replay policies are largely established comparators. |
| Significance | A reproducible counterexample is worthwhile. The practical implications remain unclear because the pretrained experiment has eight fixed evaluation prompts and two updates. |
| Technical soundness | Within-seed pairing and matched difficulty quotas strengthen the comparisons. Synthetic selection pools positions globally, while Qwen selects one per sequence, so differences across models have multiple possible causes. |
| Experimental support | Dense supervision wins on Qwen at a higher direct-token budget. Sparse rankings vary. No native throughput, memory, reload, kernel execution, or matched-time result exists. |
| Clarity | The manuscript distinguishes CPU emulation from hardware measurements. One sentence miscounts the Qwen results. Precision beats random in seeds 11 and 23, and beats hard selection in seeds 11 and 37. |
| Reproducibility | From an isolated archive, all four tests passed, the synthetic reference and matched-difficulty logs reproduced byte for byte, and all four generated TeX fragments matched. I checked the Qwen results against the archived logs. I did not independently retrain Qwen or run native hardware. |

**What would change my verdict.** A locked, adequately sized pretrained experiment with disjoint document families, paired uncertainty, and equal-supervision comparisons could establish a consequential selector result even if precision selection loses. A native efficiency claim additionally needs verified forward and input-gradient execution, a fresh-process reload, peak host and device memory, and matched total time including scoring and export. The synthetic transfer result would be clearer with separate estimates for seen and unseen feature states.

## Meta-review

**Reject, confidence 5/5.** The frozen paper establishes a counterexample to the claim that selecting the largest quantization-induced KL always improves recovery. Its originality and significance are limited by how little the experiment tells us about when that ranking transfers.

The strongest objection is state coverage. Replaying the frozen sampling code showed that 89.4–90.5% of evaluated synthetic positions had an exact feature match in the training pool. At the same budget of 615 positions, precision selection covered 110–156 distinct states, while random selection covered 386–402. Matching target-loss deciles leaves that difference unresolved.

The paired design, clear description and reproducible artifact support the narrow result. The pretrained experiment uses eight fixed evaluation prompts and two updates. Its table also shows precision beating random on seeds 11 and 23, twice rather than the once reported in the text.

**What would change the verdict:** test genuinely unseen states with coverage-matched selectors, then evaluate on locked, independently sampled documents with paired uncertainty, relevant simple baselines and enough updates to establish whether the ranking persists. Native efficiency claims would additionally require hardware traces and measured end-to-end time and memory.
