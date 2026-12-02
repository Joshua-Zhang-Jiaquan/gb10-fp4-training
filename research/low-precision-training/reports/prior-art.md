# Prior-Art Audit: Selective Self-Distillation for Native-NVFP4 Continual Adaptation

## Executive assessment

The proposed project is **not novel at the level of its individual ingredients**, but I did not find a public primary-source system that cleanly combines all of the following in one method: a dense pretrained LM converted to **native NVFP4**, a **fixed-rank adapter over a frozen packed low-precision base**, provisioning-time supervision from the model’s own higher-precision checkpoint **only at positions selected by high-precision/low-precision disagreement on the exact same student-generated prefixes**, followed by **teacher-free continual local learning** with a bounded replay budget, masked CE on new trusted tokens, and retention KL applied only to old, still-valid token positions that a prospective update would disturb. The strongest ICML-2027 claim is therefore the **composition and the selector/retention mechanism**, not “quantization recovery,” “on-policy distillation,” “selective token training,” “quantized LoRA,” or “replay distillation” separately. The closest direct quantization precedent is NVIDIA’s Quantization-Aware Distillation family: it starts from a full-precision checkpoint, keeps that checkpoint frozen as teacher, trains an NVFP4 student with output-distribution matching, and is explicitly intended to recover accuracy lost to quantization. NVIDIA’s current Model Optimizer also has an official **real-quantization QLoRA** path in which the backbone is compressed with `mtq.compress()` before adapter training. Thus, “recover NVFP4 accuracy from the original higher-precision model” and even “LoRA over a real NVFP4-compressed backbone” are no longer defensible standalone novelty claims. Likewise, student-generated-prefix distillation is established by Generalized Knowledge Distillation, which samples outputs from the student and asks the teacher for token-level distributions along those self-generated sequences. Recent quantization-specific work, especially **Right On Q**, moves even closer: its quantized student generates its own trajectories and receives full-precision teacher supervision on those very prefixes. A second 2026 work, *Train Where the Quantized Model Goes*, explicitly adds an on-policy distillation phase after low-bit QAD because fixed-prefix quantization recovery fails on long student trajectories. Selective token supervision is also crowded. Rho-1 masks the LM loss to token positions selected by reference-model excess loss; SE-KD studies selective KD explicitly and finds that student-entropy token selection can preserve or improve performance while saving teacher-logit work; CFT updates only counterfactually identified critical tokens; and ReQAT finds that FP4 reasoning failures concentrate at particular low-entropy symbolic positions and applies targeted objectives there. The potentially defensible distinction is therefore **precision sensitivity itself as the acquisition score**—e.g., divergence between the BF16 and NVFP4 distributions at a fixed prefix—rather than generic uncertainty, difficulty, loss, entropy or token criticality. The continual-learning half has equally strong partial counterexamples. Dark Experience Replay stores old logits and uses them as soft targets under bounded replay; Maximally Interfered Retrieval explicitly selects memories predicted to be most harmed by a prospective parameter update; On-Policy Replay shows that LLM continual SFT can retain prior behavior without maintaining a teacher; and a November 2026 1.5B study demonstrates sequential replay in which earlier domain teachers have disappeared and the previous-stage student supplies replay targets across five domains. What remains relatively distinctive is doing **MIR-like prospective interference detection at token granularity**, intersecting it with a “still-valid” mask, and then applying DER-like soft retention only on that intersection while the original BF16 teacher has permanently disappeared. My audit verdict is therefore **promising but claim-sensitive**. The strongest plausible paper thesis is:

> After one-time access to a full-precision source model, precision-difference-selected on-policy distillation can create an NVFP4+LoRA learner whose later adaptation needs neither the source teacher nor dense replay supervision; token-level prospective-interference replay can preserve old behavior within a fixed memory and compute budget.

That thesis still needs experimental proof. In particular, the words **“native NVFP4” and “frozen packed base” must be verified at kernel/runtime level**, because several publicly documented training paths labeled NVFP4 either use fake quantization, retain a floating-point weight representation, or dequantize packed values to BF16 before GEMM. NVIDIA’s NeMo AutoModel packed-NVFP4 LoRA path, for example, currently documents frozen packed MoE expert weights but explicitly says its GEMM runs on a BF16-dequantized operand and does not require FP4 Tensor Cores. ## Hardware and implementation feasibility

A **B200 is the clean primary target**. Transformer Engine’s current support matrix lists the full NVFP4 recipe on compute capability 10.x Blackwell datacenter GPUs, and its NVFP4 documentation lists training support on SM 10.0 and 10.3. NVFP4 uses E2M1 values with an FP8 E4M3 block scale per 16 elements plus a higher-level FP32 scale; the current recipe also includes options such as random Hadamard transforms, stochastic rounding and 2-D weight scaling. **GB10 should remain explicitly experimental, as requested.** Transformer Engine says the full NVFP4 recipe is supported on compute capability 10.x, while 12.x has only partial NVFP4 support: forward/training is available with random Hadamard transform and stochastic rounding disabled. NVIDIA does list GB10 among GPUs verified for some NIM NVFP4 inference deployments, including NVFP4+LoRA profiles, but that is deployment evidence rather than evidence for the full training recipe required here. The correct paper wording today is therefore “B200-verified training target; GB10 compatibility to be tested,” not “runs natively on DGX Spark.” NVIDIA’s Model Optimizer now materially changes the prior-art boundary. Its official QLoRA example says that real quantization first compresses an NVFP4 backbone and then trains LoRA on that quantized model; it distinguishes this from ordinary fake-QAT workflows. ModelOpt’s PTQ recipe documentation defines `nvfp4_default` as W4A4 NVFP4 across linear layers, whereas `nvfp4_weight_only` keeps BF16 activations. However, “real compressed checkpoint” does **not by itself prove that every training GEMM is executed as native W4A4 Tensor Core NVFP4**. That is the principal implementation blocker to settle before making a hardware novelty claim. The packed NeMo expert implementation demonstrates why the distinction matters: it stores two E2M1 values per byte and one FP8 scale per 16 values—about **0.5625 byte per parameter plus per-row FP32 scale overhead**—yet its backward path re-dequantizes the frozen weights and executes the GEMM on a BF16 operand. For the first reproducible model, **Qwen3-0.6B-Base** is a strong fit to the requested 0.5–1.5B range. The official checkpoint is dense, Apache-licensed within the Qwen3 release, and its configuration specifies 28 layers, hidden size 1024, FFN size 3072, 16 query heads, 8 KV heads, head dimension 128 and vocabulary size 151,936. A second model should be added only after the mechanism works, preferably another dense architecture for which the exact NVFP4 conversion path is independently verified. ### Hardware-status labels to use in the paper

| Path | Status for this project | Evidence |
|---|---|---|
| B200 + Transformer Engine NVFP4 training | **Verified hardware support** | Full NVFP4 recipe on 10.x; training on SM10.0/10.3. |
| ModelOpt real-compressed NVFP4 + QLoRA | **Verified software workflow; kernel semantics still need profiling** | Official QLoRA recipe quantizes with `mtq.compress()` then trains LoRA. |
| Packed frozen NVFP4 base whose training GEMMs remain native W4A4 | **Unverified for the exact dense configuration** | Public packed implementation exists for frozen MoE experts but can dequantize to BF16 GEMM. |
| GB10 full training recipe | **Unverified / partial** | TE documents only partial NVFP4 on 12.x; GB10 appears in NIM inference support. |
| NVFP4 + LoRA serving | **Verified deployment concept** | NVIDIA NIM publishes NVFP4+LoRA profiles on Blackwell platforms. |

The acceptance criterion for the “native” experiment should be stricter than successful execution: capture an Nsight Systems/Compute trace, identify the GEMM kernels used by each major projection, verify packed weights remain resident rather than being materialized persistently in BF16, and record whether W4A4 Tensor Core instructions actually execute. A configuration that merely loads an NVFP4 checkpoint and dequantizes it for training belongs in the **non-native control**, not the headline condition.

## Novelty audit and closest prior work

The table below treats a claim as defeated if public primary work already establishes its essential mechanism, even where datatype, scale or application differ.

| Proposed novelty claim | Strongest counterexample(s) | Audit result |
|---|---|---|
| Recover capability lost to NVFP4 using original higher-precision model | NVIDIA QAD trains an NVFP4 student against a frozen BF16 teacher. | **Not novel alone.** |
| Train the quantized model on prefixes it itself reaches | GKD trains on student-generated sequences; OnQ and low-bit OPD apply that idea specifically to quantized models. | **Not novel alone.** |
| Supervise only a small subset of token positions | Rho-1, SE-KD, CFT and ReQAT all make token-level selection central. | **Not novel alone.** |
| Select positions where quantization matters | ReQAT localizes FP4 failures to low-entropy critical tokens; OnQ analyzes teacher/student distribution mismatch on quantized trajectories. | **Partially anticipated.** I did not find, in the searched primary literature, the exact selector “BF16-vs-NVFP4 distribution divergence on identical prefixes, top-k positions only.” |
| LoRA on a frozen 4-bit base | QLoRA establishes frozen 4-bit backbone + trainable adapters; NVIDIA now provides real NVFP4 QLoRA. | **Not novel.** |
| Preserve old behavior with bounded replay of soft targets | DER stores past logits in a constant-sized replay memory. | **Not novel.** |
| Replay what a coming update will damage | MIR retrieves memories predicted to suffer maximal interference from the prospective update. | **Not novel at sample level.** Token-level prospective interference remains a credible distinction. |
| Continue without the original teacher | OPR uses no teacher or auxiliary distillation loss; sequential multi-teacher replay can continue after earlier teachers disappear by using the prior student. | **Not novel alone.** |
| Continue with LoRA under on-device resource constraints | K-Merge addresses online continual adapter incorporation under a fixed adapter-storage budget. | **Not novel as a resource goal.** |
| Count selection/scoring/generation overhead rather than only supervised tokens | SE-KD reports wall time, memory and storage effects; GKD necessarily pays generation/teacher-feedback costs; OPR explicitly discusses extra inference/replay costs. | **Good evaluation discipline, not a novelty claim.** |

### Closest five

**First — NVIDIA QAD + current ModelOpt NVFP4 QLoRA infrastructure.** This is the most dangerous baseline because it already supplies the same source model in two precisions, explicit NVFP4 recovery, and a real-compression LoRA workflow. Its key differences are that conventional QAD keeps the BF16 teacher available through recovery training, does not intrinsically select a few precision-difference positions, and is not a continual-learning method after teacher retirement. **Second — Right On Q.** OnQ is conceptually closest to provisioning: the low-bit model generates trajectories, the full-precision teacher evaluates the student’s own prefixes, and a KL-based distributional correction repairs quantization-induced reasoning failure. Its reported experiments use 2–3-bit quantization on Qwen3 models rather than NVFP4 W4A4, and it does not solve the post-provisioning continual-learning problem. **Third — Rethinking Selective Knowledge Distillation / SE-KD.** This is the strongest threat to the “few positions are enough” claim. It systematically studies position selection for autoregressive KD and identifies student entropy as an effective selector. Therefore, the proposed selector must beat **entropy-matched selection under identical teacher-call and token budgets**; comparison against dense KD alone is insufficient. **Fourth — ReQAT.** ReQAT is a direct FP4 warning that quantization errors are not uniformly distributed over tokens. It reports that low-entropy symbolic commitments are especially vulnerable and uses trace-aligned QAT plus selective entropy minimization. It also reports hardware results on B200 and DGX Spark. This means a paper cannot simply claim “first to discover precision-sensitive tokens under FP4”; it has to show that **cross-precision disagreement selects a better set than low entropy or other critical-token heuristics**. **Fifth — replay with interference-aware soft retention, represented by MIR + DER and strengthened by 2026 LLM replay work.** MIR supplies the prospective-damage criterion, DER supplies bounded replay with stored soft outputs, OPR demonstrates teacher-free continual LLM adaptation, and the November 2026 1.5B study demonstrates sequential on-policy replay over five domains when previous experts disappear. None appears to combine prospective interference, token masks, validity masks and a quantized LoRA learner, but together they remove most broader continual-learning novelty claims. ### Source-linked baseline matrix

| Baseline | Quantization / adaptation | Selector | Prefix/data source | Teacher lifetime | Acquisition / retention protocol | Compute implication |
|---|---|---|---|---|---|---|
| **PACT** | Learned clipping for low-precision QAT | Tensor/activation clipping, not token selection | Training data | None | QAT | Dense training; historical quantization baseline rather than close method |
| **QLoRA** | Frozen 4-bit quantized base + LoRA | None | SFT data | None | Adapter training | Backbone-memory reduction; all supervised positions participate. |
| **NVIDIA real NVFP4 QLoRA** | Compressed NVFP4 base + LoRA | None | SFT data | None | Adapter training after `mtq.compress()` | Official workflow exists; native-kernel behavior still needs measurement for this experiment. |
| **NVIDIA QAD** | NVFP4 student | Dense teacher/student KL | Fixed QAD corpus | BF16 teacher throughout QAD | Recover quantized model | Teacher forward pass is part of training. |
| **GKD** | General student | Student-generated data fraction | Student trajectories | Teacher throughout KD | On-policy KD | Adds student generation plus teacher scoring. |
| **Right On Q** | 2–3-bit quantized student | Candidate-wise dynamic KL | Student-generated trajectories | Full-precision teacher during recovery | Quantization recovery | On-policy generation + teacher score + student optimization. |
| **Low-bit OPD** | Sub-3-bit student after QAD | Dense on-policy teacher feedback + verifier | Student trajectories | Teacher during OPD | Reasoning recovery after QAD | Explicitly adds rollout and teacher costs. |
| **Rho-1** | Full-precision LM training | Reference-model excess loss | Existing corpus | Reference model during scoring | Selective LM objective | Full sequence enters model; loss is masked to selected positions. |
| **SE-KD** | KD | Student-entropy and other token/class/sample criteria | Training corpus | Teacher or cached teacher targets | Selective KD | Designed to cut logit/storage work and reports wall-time/memory savings. |
| **CFT** | Fine-tuning | Counterfactual critical-token score | Reasoning traces | No persistent teacher required by core idea | Train critical positions | Token mask, but selector is functional criticality rather than quantization discrepancy. |
| **ReQAT** | FP4 W4A4KV4 reasoning QAT | Low-entropy critical positions | Trace-aligned reasoning data | No BF16 KD teacher required by central selector | QAT + selective entropy objective | Hardware-relevant FP4 baseline. |
| **DER** | Arbitrary model | Random/reservoir replay | Stored old examples + logits | No historical model required after logits stored | Current loss + old-logit matching | Bounded memory; extra replay forward/backward. |
| **MIR** | Arbitrary continual learner | Predicted loss increase after prospective update | Replay buffer | None | Replay most interfered items | Selection itself costs a look-ahead/interference estimate. |
| **OPR** | LLM continual SFT | Reward-filtered on-policy old responses | Historical prompts, current model generations | No teacher | Ordinary SFT replay | Pays rollout generation but removes teacher forward and auxiliary KD. |
| **K-Merge** | Continual LoRA/adapters | Adapter selection/merging | Incoming adapters | None | Fixed adapter-storage budget | Relevant on-device resource baseline, but no token-level learning. |
| **Proposed** | Frozen packed NVFP4 base + fixed-rank LoRA | BF16↔NVFP4 divergence at provisioning; update-induced divergence ∩ validity at deployment | Student trajectories, then trusted local tokens + bounded replay | Source BF16 teacher **provisioning only** | Sparse recovery then CE+soft-retention continual learning | Must count rollout, dual scoring, selector, all transformer passes, replay, memory and elapsed time |

Two other named lines remain useful but should be relegated to supplementary comparisons rather than headline baselines. Scale-oriented native 4-bit methods address low-precision parameterization itself rather than this teacher/continual protocol, while Quartet II demonstrates that full NVFP4 training is possible and therefore weakens any broad claim that NVFP4 is intrinsically “inference-only.” The paper should cite those when defining the precision regime, but QAD, OnQ, SE-KD, ReQAT and replay/interference methods are closer experimentally.

## Reproducible pilot

### Model and quantization

Use **Qwen3-0.6B-Base** as the mandatory pilot and a single B200. Freeze the packed NVFP4 backbone after conversion and train one fixed-rank LoRA. The official architecture makes adapter arithmetic easy to publish and reproduce: 28 layers, hidden size 1024, FFN 3072, 16 Q heads, 8 KV heads and head dimension 128. Set `rank = 16`, `alpha = 32`, zero dropout initially, BF16 adapter parameters, AdamW optimizer, and target all four large projection families: QKV, attention output, gate/up and down. For a fused implementation, the dimensions implied by the official config are:

- QKV: \(1024 \rightarrow 4096\), because Q contributes \(16\times128=2048\) channels and K/V contribute \(8\times128=1024\) each.
- Attention output: \(2048 \rightarrow 1024\).
- Fused gate/up: \(1024 \rightarrow 6144\).
- Down: \(3072 \rightarrow 1024\).

These dimensions are derived from the published configuration, not stated as a Qwen training recipe. For LoRA rank \(r\), the trainable parameter count per transformer block is

\[
r[(1024+4096)+(2048+1024)+(1024+6144)+(3072+1024)]
=19{,}456r.
\]

Across 28 blocks this is \(544{,}768r\), so rank 16 gives **8,716,288 trainable LoRA parameters**. A BF16 parameter copy is about 17.4 MB in decimal units; BF16 gradients plus FP32 Adam first and second moments bring the simple parameter/gradient/moment accounting to roughly **104.6 MB**, before optimizer implementation, allocator, activation and temporary-workspace overhead. These are derived arithmetic values and should be confirmed from runtime memory telemetry.

### Provisioning acquisition

Use exactly **512 fixed prompts**, stratified before any quantization result is observed. A simple pilot distribution is 128 ordinary text-continuation prompts, 128 instruction/QA prompts, 128 mathematical/reasoning prompts and 128 code/structured-output prompts. The goal of the first experiment is not benchmark saturation but to force the selector to see several token regimes.

For each prompt, the **NVFP4 student** generates at most 128 continuation tokens. This caps acquisition at **65,536 generated continuation tokens**. Do not let the BF16 model generate a separate continuation: that would confound precision sensitivity with trajectory differences. Instead, teacher and student score the **same exact prefixes generated by the NVFP4 model**, mirroring the useful on-policy property of GKD and OnQ while isolating the precision change. At each generated position \(t\), compute a primary precision-sensitivity score

\[
s_t = JS\!\left(p_{\text{BF16}}(\cdot\mid x_{<t}),
                p_{\text{NVFP4}}(\cdot\mid x_{<t})\right).
\]

Jensen–Shannon is proposed here for bounded symmetric ranking; the actual training loss can remain forward KL. Select the **top 10% positions within each sequence**, with a floor of one selected token and a global cap that preserves the 10% budget. Save only the selected teacher target and required metadata.

The provisioning loss is

\[
\mathcal L_{\mathrm{prov}}
=
\frac{1}{|S|}
\sum_{t\in S}
D_{\mathrm{KL}}
\!\left(
p_{\mathrm{BF16}}^{(T)}(\cdot\mid x_{<t})
\;\|\;
p_{\mathrm{NVFP4+LoRA}}^{(T)}(\cdot\mid x_{<t})
\right),
\]

with \(T=1\) in the first pilot. The source BF16 teacher is then **deleted from the training process** after provisioning; retain its immutable checkpoint only for offline evaluation if licensing and experimental policy permit.

A crucial implementation detail follows from Rho-1: masking 90% of the loss does not make the transformer trunk 10× cheaper because the entire sequence still passes through the network. Rho-1 explicitly feeds the full sequence and masks the objective; SE-KD’s efficiency gains depend partly on avoiding expensive teacher/logit operations on unselected positions. Therefore, report “selected supervision positions” separately from “tokens processed by the transformer.” ### Continual deployment

Run **five episodes**. Each episode receives a fixed capped set of trusted local training tokens plus a held-out local evaluation split. For a small pilot, use 128 new sequences per episode, each capped at 128 target tokens, giving at most **16,384 newly supervised tokens per episode**. Keep the replay memory fixed at **16,384 old target tokens total**, so memory does not grow with episode count.

Use reservoir replacement as the simplest invariant-memory baseline because DER already establishes reservoir replay as a practical bounded-memory mechanism. For every new episode, train with:

\[
\mathcal L_e=
\underbrace{
\frac{1}{|N|}
\sum_{t\in N}
-\log p_\theta(y_t\mid x_{<t})
}_{\text{masked CE on trusted new positions}}
+
\lambda
\underbrace{
\frac{1}{|R^\star|}
\sum_{t\in R^\star}
D_{\mathrm{KL}}(q_t^{\mathrm{old}}\|p_\theta(\cdot\mid x_{<t}))
}_{\text{old valid positions predicted to be disturbed}}.
\]

Here \(R^\star = R_{\rm valid}\cap R_{\rm disturbed}\). “Valid” must be external to the model’s convenience: the replay record should carry a version/status field, and a token is excluded if the underlying local fact or policy has explicitly been superseded. This prevents the retention term from preserving behavior that the new episode is intended to change.

For the first pilot, use an **exact shadow-step interference selector** rather than a sophisticated approximation:

1. Save the tiny LoRA and optimizer state.
2. Take one CE-only candidate update on the incoming batch.
3. Score a replay candidate pool before and after that candidate update.
4. Let  
   \[
   d_t=D_{\rm KL}\!\left(p_{\rm before}(\cdot|x_{<t})\|
                         p_{\rm after}(\cdot|x_{<t})\right).
   \]
5. Retain the highest-\(d_t\) valid old positions.
6. Restore the LoRA/optimizer state.
7. Make the real update with new-token CE plus selected retention KL.

This is deliberately expensive but experimentally clean: it is the token-level analogue of MIR’s “what will this update damage?” criterion rather than a post-hoc forgetting metric. MIR is therefore the mandatory retrieval baseline. The retention target \(q_t^{\rm old}\) should have two implementations. The **main teacher-free implementation** stores sparse old logits or top-\(k\) probability mass with an “other” bucket at replay insertion time, DER-style. The diagnostic alternative keeps the previous episode’s LoRA adapter frozen only for the duration of the next episode, scores replay targets online, and then discards it. The former is the stronger deployment claim because no secondary model instance is necessary; DER establishes the general feasibility of replaying saved outputs instead of retaining historical models. ### Acquisition and retention metrics

Measure recovery immediately after quantization and after provisioning using the same fixed external evaluation battery. Report at minimum:

\[
\text{recovery fraction}
=
\frac{M_{\rm recovered}-M_{\rm rawNVFP4}}
     {M_{\rm BF16}-M_{\rm rawNVFP4}},
\]

where higher \(M\) means better performance.

Across five episodes, record current-episode acquisition, mean previous-episode retention, final average score, backward transfer/forgetting, and the untouched base-capability score. OPR and recent sequential on-policy replay work reinforce that continual evaluation should separate new-task acquisition from old-task retention rather than collapse them into one terminal number. ## Training arithmetic and compute accounting

The paper should publish a **resource ledger**, not merely “distillation tokens.” This is important because selective supervision can look arbitrarily efficient if teacher scoring, student rollout, replay selection and full-sequence backward passes are omitted.

For provisioning, report the following separately:

\[
T_{\rm prov}
=
T_{\rm gen}^{L}
+
T_{\rm score}^{H}
+
T_{\rm score}^{L}
+
T_{\rm select}
+
T_{\rm train},
\]

where \(L\) is low precision and \(H\) is high precision. If low-precision logits from generation are reused for the selector, count that optimization explicitly rather than silently setting \(T_{\rm score}^{L}=0\).

The token ledger should contain at least:

| Quantity | Definition in pilot |
|---|---|
| Prompt-prefill tokens | All 512 input prefixes processed during generation |
| Generated tokens | Up to 65,536 NVFP4 continuation tokens |
| BF16 scored positions | Every generated prefix if exact divergence is computed densely |
| NVFP4 scored positions | Every generated prefix unless logits are reused from generation |
| Selected teacher positions | 10% of continuation positions, nominally ≤6,554 |
| Student training input tokens | **All sequence tokens passed through the trunk**, not just selected positions |
| LM-head/KL positions | Selected positions if selective output projection is implemented |
| Replay candidate scoring | All old candidate positions examined for disturbance |
| Retention positions | Only valid, top-disturbed replay positions |
| New CE positions | Trusted local target positions only |

That distinction is supported by selective-training precedent: Rho-1 masks token losses while still processing full sequences, and SE-KD explicitly studies where selective computation/storage can actually remove overhead. For every condition, record:

\[
C = \{
\text{wall-clock seconds},
\text{GPU-seconds},
\text{peak allocated memory},
\text{peak reserved memory},
\text{persistent model bytes},
\text{replay bytes},
\text{teacher-target bytes},
\text{generation tokens},
\text{scored tokens},
\text{training tokens},
\text{optimizer steps}
\}.
\]

Where practical, also report achieved tokens/s during generation, scoring and training separately; a single aggregate throughput number hides which part of the method dominates.

The core efficiency comparison should be **iso-total-cost**, not only iso-selected-token. In particular, compare the proposed 10%-position method with dense QAD under both: (a) equal number of student optimizer steps and (b) equal total measured GPU-seconds. A selective method that performs less KD but consumes its savings in dual scoring and MIR-style replay selection has not demonstrated resource efficiency.

For deployment, the shadow-step selector roughly adds an extra adapter optimization plus at least one replay rescoring phase per selection event. That cost is part of the method. The first pilot can reduce it by running interference selection once every \(K=4\) real updates and reusing the resulting replay subset for four steps; \(K\) should then be logged as a first-class hyperparameter.

Storage also deserves exact accounting. Full-vocabulary logits are expensive with a 151,936-token vocabulary. At two bytes per logit, one dense probability vector is roughly 304 kB; thousands of saved positions quickly erase the memory advantage of a tiny replay set. This is derived from Qwen’s official vocabulary size. A practical sparse target should therefore store, for example, top-32 logits plus token IDs and one residual-mass scalar, with dense targets retained only for a small audit subset to measure approximation error.

## Smallest decisive ablations

The minimal study should answer mechanism questions rather than enumerate dozens of hyperparameters.

| Ablation | Conditions | What it decides |
|---|---|---|
| **Selector** | dense QAD; random 10%; student-entropy top 10%; ReQAT-style low-entropy 10%; BF16↔NVFP4 JS top 10% | Whether “precision-sensitive” selection adds information beyond established selective-KD signals. SE-KD and ReQAT make these the essential controls. |
| **Prefix distribution** | fixed reference continuations vs NVFP4 student-generated continuations, holding scored/selected tokens constant | Whether on-policy prefixes matter after controlling compute. GKD and OnQ make a fixed-prefix-only comparison inadequate. |
| **Quantization execution path** | fake-QAT/dequantized training vs real packed checkpoint vs verified native W4A4 Tensor Core path | Whether the claimed native-NVFP4 result survives actual packed/native execution rather than simulation. |
| **Retention mechanism** | CE-only; random replay CE; DER-style all-replay KL; MIR sample retrieval + KL; proposed token-level disturbance ∩ validity + KL | Whether token-level selective retention improves the acquisition/forgetting frontier rather than merely benefiting from replay. |
| **Teacher lifetime** | BF16 teacher available only during provisioning vs teacher also available during deployment | Quantifies the actual price of teacher retirement and prevents the deployment claim from being conflated with conventional perpetual-teacher distillation. NVIDIA QAD is the relevant perpetual-teacher comparator. |

Two additional sweeps are enough after those five pass: selection fractions **5%, 10%, 20%**, and LoRA ranks **8, 16, 32**. Do not start with a large rank/temperature/replay-grid search; it would blur whether the central selector and retention hypothesis works.

A decisive provisioning result would show that **JS-top-10% matches or exceeds dense QAD recovery under lower total measured cost, and beats random, high-entropy and low-entropy 10% controls at the same total scoring and training budget**. A decisive deployment result would show that **disturbance-masked soft replay moves the Pareto frontier of new-episode acquisition versus old-episode retention at fixed memory and GPU-seconds**, not merely that it forgets less because it replays more.

## Ranked unresolved issues for a second research pass

1. **Native packed-training semantics are the highest-priority blocker.** Current NVIDIA documentation verifies NVFP4 training on B200 and separately verifies real-compressed QLoRA, but public packed-training examples can also dequantize FP4 weights to BF16 GEMMs. Before the method is described as “native NVFP4 continual training,” kernel traces must establish what executes on the dense Qwen pilot. 2. **The selector may collapse to entropy or margin.** SE-KD already shows that student entropy is a strong selective-KD score, while ReQAT argues that low-entropy decisions can be FP4-fragile. Those point in opposite directions, making this a particularly informative test: compute correlations and overlap among JS precision divergence, student entropy, teacher entropy, next-token margin, argmax disagreement and loss. 3. **“Frozen packed base + LoRA” has two materially different semantics.** One implementation computes \(Q(W)x+\Delta W x\), preserving the quantized base exactly; another forms or approximates \(Q(W+\Delta W)x\), causing adapter changes to interact with quantization. These are not equivalent. The paper must state which representation is used in training and deployment and keep it constant across baselines. NVIDIA’s current real-quantized QLoRA support makes this an implementation question, not a terminology detail. 4. **Sparse KL storage can dominate replay memory unless vocabulary compression is specified.** DER’s stored-logit idea is attractive, but language-model vocabularies are vastly larger than the classifier outputs in classical continual-learning benchmarks; Qwen3-0.6B alone has 151,936 vocabulary entries. A top-\(k\), quantized-logit or previous-adapter solution needs a measured accuracy/storage curve. 5. **“Still-valid” is currently an oracle assumption.** If validity comes from versioned trusted local data, the experiment is clean. If it must be inferred automatically, that inference mechanism becomes another research component and can leak future information. The first paper should use explicit version metadata and measure an intentionally stale-replay control before attempting learned validity detection.

6. **Prospective token interference may be too expensive.** MIR establishes the conceptual value of looking ahead to what an update will damage, but doing so over LM token distributions can require substantial extra forward work. The shadow-step implementation should be treated as the gold-standard selector; a second pass can test cheaper proxies such as gradient dot products, adapter-space influence scores or stale interference scores. 7. **The continual adapter may saturate even if forgetting is controlled.** A single fixed-rank LoRA has finite representational capacity across five successive episodes. K-Merge and other continual-adapter work exist precisely because long streams raise adapter-capacity and interference issues. If rank-16 retention fails late while rank-32 succeeds, the limitation may be capacity rather than the replay criterion. 8. **Recovery should be separated from reasoning-specific recovery.** ReQAT and OnQ are especially strong on long-form reasoning, while the proposed mechanism is broader. A result only on math/code could be interpreted as a variant of those lines; a convincing paper should demonstrate at least one ordinary language/domain-shift setting where the same precision-difference selector works. 9. **GB10 is a secondary portability experiment, not the first proof point.** Transformer Engine currently gives B200-class 10.x hardware the cleanest full-recipe support while 12.x NVFP4 has restrictions. A successful GB10 result would be useful for the “one local GPU” story, but failure there should not confound the algorithmic hypothesis. 10. **The eventual ICML claim should be framed around a measured end-to-end frontier.** Prior work already covers nearly every ingredient separately. What can still be compelling is evidence that, under the same single-GPU memory and total-time budget, the proposed system reaches a better three-way frontier of **post-NVFP4 recovery, new-episode acquisition and old-capability retention after permanent source-teacher retirement**. Dense QAD, OnQ, SE-KD/ReQAT selectors, QLoRA, DER and MIR collectively define the minimum baseline set that must be beaten for that claim to survive review.
