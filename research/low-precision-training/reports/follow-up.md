# Second Independent Prior-Art Audit: Selective NVFP4 Recovery, Replay, and SM121a Evidence

## Bottom line

The new three-seed result materially weakens the simplest version of the project hypothesis. Selecting the top 10% of token positions by cross-precision KL produced held-out KL 0.006134, versus 0.005607 for a target-loss selector and 0.005414 for random selection. Because only the three-seed means are available and no per-seed values, standard deviations, or paired differences were supplied, this establishes a **directional failure of naive top-KL selection**, not a statistically resolved ordering among selectors. The first experiment therefore does **not** distinguish whether high conversion KL is selecting redundant examples, intrinsically hard/noisy states, very large but mutually cancelling gradients, or states whose local repair simply does not generalize.

The strongest newly identified prior-art collision is **OnlineQAT**, published in October 2026. It explicitly quantizes Qwen3, lets the quantized student generate its own trajectories, queries a frozen full-precision model on the resulting student-visited prefixes, and performs on-policy distillation to recover the quantization-induced behavioral gap. Its authors frame exactly the fixed-prefix versus deployed-student-prefix mismatch that motivated the first-pass proposal. OnlineQAT uses W2/W3 affine weight quantization rather than native NVFP4, performs dense rather than precision-sensitive token selection, and retains the teacher during its recovery stage, so it does not close the project's narrower claims around *selective* cross-precision acquisition, a frozen *packed native NVFP4* base with LoRA-only updates, or subsequent teacher-free continual learning. But it makes “student-generated continuations + same-model higher-precision teacher + quantization recovery” prior art rather than a novelty axis. See OnlineQAT §1, §3.1 and §3.2. A second strong collision is NVIDIA's **NVFP4 QAD**. Its report defines QAD as KL from the original high-precision model into an NVFP4 student and shows that, for the studied post-trained models, QAD can recover the BF16 output distribution substantially better than ordinary target CE/QAT. The public Model Optimizer implementation exposes NVFP4 QAD workflows and keeps a full-precision teacher during distillation. Thus “recover NVFP4 conversion loss by self-distilling from the source model” is also not novel by itself. The remaining opportunity is in **where teacher queries are spent, how they are retained after the teacher disappears, and whether the deployed base is genuinely native packed W4A4 rather than fake-quantized high-precision weights**. See QAD §3.1–3.2 and the official Model Optimizer QAD implementation. My ranking of the five closest public primary-source precedents is therefore:

| Rank | Prior work | Collision with this project | Important gap that remains |
|---|---|---|---|
| 1 | **OnlineQAT** | Same-model teacher/student, quantization gap, student-generated prefixes, on-policy logit distillation | W2/W3 affine rather than NVFP4; dense Stage-2 supervision; teacher retained through recovery; no continual replay stage. |
| 2 | **NVIDIA QAD** | Native NVFP4 target, original BF16 model as teacher, KL-based accuracy recovery | Dense QAD rather than a budgeted precision-sensitive acquisition policy; underlying trainable high-precision weights/fake quantization rather than frozen packed base + LoRA; no teacher-free retention. |
| 3 | **LLM-QAT** | Data-free/self-generated distillation for low-bit LMs; teacher supplies predictive distribution | Integer-style simulated quantization, not NVFP4; generated recovery corpus is not your selective identical-student-rollout protocol. Official Meta code exists. |
| 4 | **ReQAT** | Explicit NVFP4 W4A4 recovery for reasoning LMs; full end-to-end quantization-aware recovery objective | Uses fixed reasoning traces and its own TAQ/SEM/Q-FIT recipe rather than selective on-policy cross-precision positions and post-teacher replay. Official code exposes the core objectives. |
| 5 | **GKD / on-policy distillation** | Establishes student-generated trajectories followed by teacher feedback as a general LM-distillation protocol | Not a quantization method and not selective acquisition, but it removes on-policy teacher querying itself from the novelty ledger. |

I did not find a public official code repository linked for OnlineQAT in the indexed primary sources as of December 1, 2026; that absence should be treated as a reproducibility limitation, not evidence that no code exists. The paper itself is enough to invalidate a broad on-policy-quantization-recovery novelty claim. ## What the failed high-KL selector is actually testing

A token's conversion KL,
\[
s_{\mathrm{KL}}(t)=D_{\mathrm{KL}}\!\left(p_{\mathrm{hi}}(\cdot\mid h_t)\,\Vert\,p_{\mathrm{lo}}(\cdot\mid h_t)\right),
\]
is a **prediction-space discrepancy**, not a gradient utility score. Two high-KL positions can have nearly identical LoRA gradients and therefore be redundant, or they can have large opposing gradients and cancel. Conversely, a moderate-KL position can carry a gradient direction that represents many other positions. Gradient-matching work makes precisely this distinction: CRAIG selects a coreset intended to approximate the full gradient, while GradMatch explicitly minimizes the discrepancy between weighted subset gradients and the training or validation gradient and uses OMP rather than ranking individual scalar scores. GradMatch §2–§3 further shows why a set criterion can differ fundamentally from pointwise “hardness.” There is an equally credible **outlier/difficulty** explanation. EL2N/GraNd work found that high-error/high-gradient examples can identify important examples but also detect noisy data, while Dataset Cartography separates easy, ambiguous and persistently hard instances and reports that hard-to-learn examples are disproportionately associated with labeling problems whereas ambiguous examples can be more useful for OOD generalization. Those results are not directly transferable from supervised classification to LM token positions, but they are a primary-source reason not to equate “largest discrepancy” with “best training subset.” The cheapest control that separates these hypotheses is **difficulty-conditioned selection followed by a diversity perturbation**. Use the *same student rollouts* and the same 10% selected-token budget. Define token difficulty independently of conversion KL—for example, high-precision negative log probability of the actually generated next token,
\[
d_t=-\log p_{\mathrm{hi}}(y_t\mid h_t),
\]
or, as a robustness check, teacher entropy. Split candidates into ten equal-count difficulty bins. Within every bin select the same fraction under four policies: stratified-random; highest conversion KL; highest KL after dropping the extreme top 1% KL tail; and highest KL followed by a diversity selection over a fixed hidden-state or gradient sketch. This is directly motivated by the set-selection logic of GradMatch/CRAIG, while the hard-versus-ambiguous distinction is motivated by Dataset Cartography. The **smallest discriminating version** does not need a full coreset implementation. For every scored token, retain the student's final hidden vector already produced during the forward pass; normalize it; choose 2× the desired number by KL inside each difficulty bin; then greedily k-center/farthest-first down to the original 10% total budget. This adds no model forward pass and only an \(O(Nkd)\) selection calculation over cached vectors. A stronger second-stage test replaces hidden vectors with 128-dimensional random projections of per-token LoRA gradients. That requires per-example gradient extraction and is substantially more expensive, so it should only be run if hidden-state diversity rescues KL. GradMatch's official CORDS implementation contains gradient-matching, CRAIG, facility-location and diversity baselines that can be used as reference implementations rather than inventing a new coreset optimizer. The decision rule should be explicit. If **difficulty-conditioned high-KL still loses to difficulty-conditioned random**, the scalar KL ranking itself is harmful. If truncating the extreme KL tail fixes most of the gap, the evidence favors the *outlier/extreme-hardness* explanation. If ordinary high-KL remains poor but the diversity-filtered high-KL subset recovers or beats random, the evidence favors *redundancy*. If gradient-diverse selection helps while hidden-state diversity does not, the redundancy is specifically optimization-space rather than representation-space. If none helps, conversion KL is probably measuring repair magnitude without measuring downstream utility, and the acquisition claim should move from “largest KL positions” to a learned or gradient-aware set objective.

For the next run I would use a gate of **paired improvement across all three seeds**, not a difference of pooled means. Promote a selector only if it beats the matched stratified-random control on held-out KL in all three paired seeds and improves the mean by at least 5% relative; with the current random mean 0.005414, that pragmatic threshold is approximately 0.005143. This is an engineering gate, not a statistical significance claim. A paper-facing result should report every seed, mean, standard deviation, and paired bootstrap or permutation interval over the held-out prompts.

## Retrospective drift is not MIR

The deployment selector should not be called MIR merely because it ranks “changed” memory tokens. Original MIR is **prospective**: before taking the incoming update, it creates virtual parameters
\[
\theta^v=\theta-\alpha\nabla_\theta L_{\mathrm{new}}(\theta)
\]
and ranks replay candidates by the *predicted increase* in their old loss,
\[
s_{\mathrm{MI1}}(i)
 =L_i(\theta^v)-L_i(\theta).
\]
The paper's §3.1 also defines MI-2, which compares the post-update loss with the best stored historical loss rather than only the present loss. It first samples a candidate subset \(C\) from memory and only then does interference ranking, both to reduce cost and provide some diversity. The authors' official implementation is public. For this project, **retrospective logit drift** is instead
\[
s_{\mathrm{drift}}(i)
 =D_{\mathrm{KL}}\!\left(q_i^{\mathrm{stored}}\Vert
 p_\theta(\cdot\mid h_i)\right),
\]
where \(q_i^{\mathrm{stored}}\) is a teacher or previous-student distribution cached when that replay position was acquired. It requires no virtual new-data update; it asks which memories have *already* moved. This is closer in spirit to dark-logit replay than to MIR.

A faithful **token MIR** adaptation would use the stored distribution as the old target:
\[
L_i(\theta)=
H(q_i^{\mathrm{stored}},p_\theta(\cdot\mid h_i)),
\]
then score
\[
s_{\mathrm{MIR}}(i)=L_i(\theta^v)-L_i(\theta).
\]
This is prospective interference relative to the current state. A stricter MI-2 analogue stores the best historical replay loss \(L_i^\star\) and uses
\[
s_{\mathrm{MIR2}}(i)=L_i(\theta^v)-\min\{L_i(\theta),L_i^\star\}.
\]
That distinction exactly tracks the two alternatives in MIR §3.1. There is an important causal test here. A replay position can have **large retrospective drift but negative prospective interference**—it was damaged earlier, but the current new-data update would repair it. Conversely, a presently well-preserved token can have small drift yet very positive MIR because the next update is about to damage it. Ranking these selectors separately is therefore decisive rather than cosmetic.

The smallest deployment ablation is four replay policies with the same replay-token count, same candidate pool and same episode data: uniform; retrospective stored-logit drift; MIR-1 using stored logits; and MIR-2 using stored logits plus historical minimum. Candidate scoring cost should be reported separately. Uniform costs no extra model scoring. Retrospective drift costs one current forward over candidates if the stored target is already cached. MIR adds a virtual adapter update and a second candidate forward at \(\theta^v\), so in the straightforward implementation it adds approximately **one extra candidate forward over retrospective drift plus the virtual-gradient computation**. Original MIR deliberately limits this with random preselection \(C>B\). A useful acquisition/retention decision gate is: keep MIR only if, at equal total training tokens, **old-episode held-out KL after episode five improves by at least 10% over retrospective drift while candidate-scoring wall time increases by no more than 25% of episode training time**. Otherwise drift is operationally better even if MIR is more principled.

## Cached-logit byte accounting

Qwen3-0.6B-Base's official configuration has vocabulary size 151,936, hidden size 1,024, intermediate size 3,072, 28 layers, 16 query heads, 8 KV heads and independent head dimension 128; its context limit is 32,768. This corrects the first-pass risk of accidentally using the post-trained 0.6B config, whose context metadata differs. At that vocabulary size, caching a complete teacher vector in BF16/FP16 is
\[
151{,}936\times2=303{,}872\ \text{bytes/token},
\]
about 296.75 KiB per retained token. For illustration, 512 prompts × 256 retained rollout positions would require about **39.83 GB decimal / 37.09 GiB** solely for the full logits. This is why replay-byte accounting can completely reverse conclusions drawn from “number of supervised tokens.”

For top-\(k\) storage, a simple representation with FP16 logits or probabilities, uint32 token IDs and one FP32 tail mass costs approximately
\[
6k+4\ \text{bytes/token}.
\]
That is 196 B at \(k=32\), 388 B at \(k=64\), and 772 B at \(k=128\), corresponding to about 1,550×, 783× and 394× less storage than a full FP16 vocabulary vector. At 512×256 positions, the respective stores are about 24.5, 48.5 and 96.5 MiB. These figures exclude prefix tokens, record indices, alignment and filesystem/container overhead.

A single tail-mass scalar does **not** preserve the exact full-vocabulary teacher KL. From top-\(k\) teacher probabilities plus \(m_{\mathrm{tail}}\), one knows the aggregate teacher mass outside the top-\(k\), but not its allocation over the tail vocabulary. A clean compressed objective is therefore a **\(k+1\)-bucket KL**: preserve the \(k\) explicit teacher probabilities and compare the teacher tail mass against the student's summed probability outside those same IDs. That objective is well defined, but it is an approximation to the original full-vocabulary KL.

The byte-matched control must exploit this compression rather than simply cache equal numbers of positions. For every replay budget \(B\) bytes compare: full logits at \(n=B/303{,}872\) positions; top-32 at \(n=B/196\); top-64 at \(n=B/388\); top-128 at \(n=B/772\); and target-only replay, which stores a token ID plus whatever prefix/reference metadata is common to every method. If full logits beat top-\(k\) at equal token count but lose at equal bytes, the claimed benefit is a storage-allocation effect rather than a superior target representation.

The smallest tail-mass test is \(k\in\{16,32,64,128\}\) with three controls: top-\(k\) renormalized to unit mass; top-\(k\)+one tail bucket; and full logits. The decisive gate is whether the cheapest compressed representation lies within **5% relative held-out KL of full-logit replay at equal positions** and beats full logits at equal bytes. If not, caching teacher distributions is likely too costly for the teacher-free story.

## Native NVFP4 arithmetic versus simulation

The project must use three separate labels in every result table: **simulated/fake quantization**, **packed weight-only computation**, and **native W4A4 tensor-core computation**. NVIDIA Model Optimizer QAD starts from high-precision trainable weights and models quantization effects during QAT/QAD before export, so it is not evidence that a frozen packed NVFP4 tensor is being used as the persistent training-time base. Transformer Engine's NVFP4 format is E2M1 data with an E4M3 block scale and one FP32 global scale; current documentation says weights use 2-D scaling by default. More importantly for this LoRA setting, native linear training has different operands for fprop and dgrad: fprop consumes rowwise input and rowwise weight, while dgrad consumes rowwise output-gradient and **columnwise weight**. NVFP4's documented representation therefore maintains rowwise and columnwise packed forms, with the columnwise data physically transposed and separately laid out scaling metadata. This matters even when the base weight is frozen: the base has no wgrad, but its dgrad is still needed to propagate gradients into adapters in earlier layers. Consequently, a memory claim of “4 bits per frozen base weight” is incomplete for a native fprop+dgrad implementation. The packed numerical payload alone is 0.5 byte/weight **per stored orientation**, and NVFP4 also needs E4M3 scaling metadata, alignment padding and FP32 global scale state. Transformer Engine documents rowwise scales as `[A, B/16]`, columnwise scales as `[B, A/16]`, with padding of the first scale dimension to 128 and the second to four. It also provides explicit NVFP4 packed-data and scale transpose operations. The FP32 global scales themselves are not the memory problem: the NVFP4 definition specifies one FP32 global factor per tensor, just four persistent bytes per factor. The dominant persistent overhead is the second packed orientation plus E4M3 scale arrays and padding. Any pilot should therefore record `rowwise_data`, `columnwise_data`, row/column scale arrays, global FP32 scale(s), adapter weights, gradients, optimizer states, activations and KV cache separately rather than report only checkpoint size. There is also a crucial **B200 versus GB10 support distinction**. Transformer Engine 2.21 explicitly lists NVFP4 *training* support for SM 10.0 and SM 10.3, whereas inference is listed as SM 10.0+. B200 is SM100-class and therefore falls inside the supported training path. DGX Spark/GB10 is an SM121/compute-capability-12.1 device with hardware FP4 tensor cores, and NVIDIA's inference stacks now expose NVFP4 profiles on it, but this does **not** imply that Transformer Engine's full NVFP4 training recipe supports SM121. On the other hand, CUTLASS now contains Blackwell SM120 NVFP4 GEMM examples whose compile guards explicitly include `CUTLASS_ARCH_MMA_SM121_SUPPORTED`, and CUDA tooling recognizes `sm_121a`. Thus an SM121 custom GEMM is technically testable even though TE's packaged training recipe is not a verified GB10 path. This is the right distinction between “hardware can execute block-scaled FP4 arithmetic” and “the training software stack supports the proposed frozen-packed-LoRA graph.” The **cheapest credible hardware evidence** is therefore not an end-to-end five-episode training run. It is a physical single-DGX-Spark microprofile of the exact projection shapes, followed by B200 only if the kernel logic is sound. On the GB10: confirm `torch.cuda.get_device_capability()==(12,1)`; compile an NVFP4 CUTLASS probe for SM121a; instantiate fprop and dgrad separately with persistent prepacked rowwise and columnwise weights; exclude repacking from the steady-state kernel measurement but report one-time packing cost; then compare against BF16 GEMM for the same \(M,N,K\), batch/sequence shapes. The official CUTLASS NVFP4 examples are the cheapest primary-source starting point for this probe. For Qwen3-0.6B-Base, useful projection shapes follow directly from its official architecture: Q has output width \(16\times128=2048\), K and V each \(8\times128=1024\), and the MLP expands from 1024 to 3072. These small matrices are exactly where an FP4 kernel may be latency- or bandwidth-limited rather than realizing headline tensor-core throughput, making physical profiling indispensable. The hardware gate should be harsh: call the path **native W4A4** only if profiler traces show an NVFP4/block-scaled tensor-core GEMM for both projection fprop and base-weight dgrad with the persistent packed weight buffers. If the implementation unpacks weights to BF16 and calls a BF16 GEMM, report it as **packed weight-only BF16 compute**, even if the checkpoint is stored as E2M1. If it uses STE around BF16 master weights, report **simulated QAT**. Do not aggregate these categories in the same throughput claim.

## Pilot, accounting, and decision gates

The next pilot should preserve the first report's compact scale—Qwen3-0.6B-Base, 512 prompts, five episodes and rank-8 LoRA—but split the science into two experiments so kernel feasibility cannot contaminate the selector result. The official base model is a 28-layer dense causal LM with 1,024 hidden width and 151,936-word vocabulary, making it small enough that the acquisition study can run first under a controlled synthetic E2M1 operator while native-kernel work proceeds independently. For **conversion acquisition**, generate exactly one student rollout per prompt and reuse those token prefixes for every selector. Run the high-precision and converted model on those identical prefixes once and cache only the statistics required by each selector. Compare random; target-loss; raw high-KL; difficulty-stratified high-KL; stratified high-KL with the top 1% KL tail excluded; and stratified high-KL plus hidden-state k-center. Keep exactly the same number of supervised positions and optimizer updates. Candidate scoring, generation and training tokens must all be reported separately.

For **continued learning**, discard the high-precision teacher after provisioning. Each episode gets trusted local tokens for masked CE and a bounded old-memory sample. Compare uniform replay, retrospective logit drift, MIR-1 and MIR-2 with identical replay-token budgets. Then repeat the winning pair at a matched replay-byte budget using target-only, top-32+tail, top-64+tail and full logits. MIR's primary paper supplies the appropriate prospective before/virtual-after distinction and candidate preselection procedure. The accounting line for every condition should be
\[
T_{\mathrm{total}}=
T_{\mathrm{generation}}+
T_{\mathrm{teacher\ score}}+
T_{\mathrm{student\ score}}+
T_{\mathrm{selector}}+
T_{\mathrm{train}}+
T_{\mathrm{replay\ score}}+
T_{\mathrm{pack}},
\]
with GPU wall-clock seconds and total processed tokens reported for each term. “10% supervised tokens” is not a compute budget when one selector has to score 100% of candidates with two models.

Likewise, report bytes as
\[
B_{\mathrm{total}}
=B_{\mathrm{packed\ base,row}}
+B_{\mathrm{packed\ base,col}}
+B_{\mathrm{block\ scales}}
+B_{\mathrm{global\ scales}}
+B_{\mathrm{LoRA}}
+B_{\mathrm{optimizer}}
+B_{\mathrm{replay}}
+B_{\mathrm{KV/activations,peak}}.
\]
Transformer Engine's documented requirement for row/column NVFP4 forms makes the first two terms non-optional for a truthful native fprop+dgrad accounting unless a custom kernel proves otherwise. The ranked unresolved issues for the next research pass are: **first**, whether difficulty-conditioned/diversity-aware selection reverses the current failure of top-KL; **second**, whether a top-\(k\)+tail replay target preserves enough dark knowledge per byte to beat target-only replay; **third**, whether prospective token MIR provides enough retention to repay its virtual-update scoring cost; **fourth**, whether SM121a can execute the exact small Qwen projection fprop+dgrad path without BF16 dequantization while keeping packed weights persistent; and **fifth**, whether the resulting combination still has a novelty claim after OnlineQAT and NVFP4 QAD are treated as direct prior art. OnlineQAT makes the fifth issue substantially more urgent than it appeared in the first pass. ## One implementable change now

Replace the current global top-10%-KL acquisition rule with **difficulty-stratified KL plus a cheap representation-diversity filter**. It preserves your identical student rollouts, requires no additional teacher or student forward pass, directly tests the two leading explanations for the failed selector, and can be compared against an exactly difficulty-matched random control. The rationale is supported by gradient-coreset work showing that set coverage matters beyond pointwise difficulty and by data-map work showing that “hard” and “ambiguous” examples have different training value. ```python
# inputs are produced by the existing identical-rollout scoring pass
# kl[t]      = KL(high_precision || converted) at token t
# nll[t]     = -log p_high_precision(generated_token_t | prefix_t)
# h[t]       = normalized final student hidden state at token t
# budget     = floor(0.10 * number_of_candidate_tokens)

def select_tokens(kl, nll, h, budget, n_bins=10, preselect_ratio=2):
    selected = []

    # Equal-count bins make selected difficulty distribution match the pool.
    bins = quantile_bins(nll, n_bins)

    for idx in bins:
        b = round(budget * len(idx) / len(kl))
        if b == 0:
            continue

        # Diagnostic option: exclude only the extreme conversion outliers.
        cutoff = quantile(kl[idx], 0.99)
        eligible = idx[kl[idx] <= cutoff]

        # Preserve KL pressure, but do not let near-duplicate states fill the set.
        m = min(len(eligible), preselect_ratio * b)
        cand = topk_indices(eligible, kl, m)

        # Greedy farthest-first in already-computed hidden space.
        # Seed with largest-KL candidate; thereafter maximize distance
        # to the currently selected set.
        chosen = [cand[argmax(kl[cand])]]
        while len(chosen) < min(b, len(cand)):
            d = min_cosine_distance(h[cand], h[chosen])
            chosen.append(cand[argmax(d)])

        selected.extend(chosen)

    return selected[:budget]
```

Run four paired arms on the same saved rollouts: stratified-random, stratified-high-KL, stratified-high-KL with the 99th-percentile truncation, and the code above. If truncation alone repairs the result, treat high conversion KL as an **outlier-sensitive** score and stop pursuing the top tail. If only the diversity version repairs it, treat raw KL as **redundant** and move the next pass toward GradMatch/CRAIG-style gradient sketches. If neither beats stratified-random across all three paired seeds, retire “high conversion KL selects the best repair tokens” as a core claim and keep KL only as a diagnostic. This experiment is the smallest one that changes the project's direction rather than merely adding another selector benchmark.
