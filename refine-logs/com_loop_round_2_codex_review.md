**Round 2: 7.65/10 — REVISE**, up from **6.65/10**. **Not ready for submission.**

The **Problem Anchor is preserved**, and **CoM-Fold is now a substantially sharper dominant contribution**. The two-matrix proposition survives scrutiny. However, the statement that all Round-1 objections are “100% resolved” is incorrect: several fixes remain specifications, two purported reconciliations contradict the code, and the proposed diagnostic does not yet support its causal decision rule.

I directly read the [Round-2 bundle](/Users/moon/.gemini/antigravity/scratch/superaris-workspace/refine-logs/codex_round_2_com_loop_review_bundle.md), [revised proposal](/Users/moon/.gemini/antigravity/scratch/superaris-workspace/refine-logs/round-1-com-loop-refinement.md), writer’s rebuttal, executable Python, updated Stage-C JSONs, and original Stage-A/D results. This is the requested same-thread re-evaluation; no experiments or project files were changed.

**CALIBRATION: none.** No human-curated good/bad proposal anchors were supplied.

| Dimension | Weight | Round 1 | Round 2 | Assessment |
|---|---:|---:|---:|---|
| Problem Fidelity | 15% | 8 | **9** | Report-free compression and multi-task 3D transfer remain central. |
| Method Specificity | 25% | 7 | **8** | Correct mathematical core; residual equation, accounting, and protocol inconsistencies remain. |
| Contribution Quality | 25% | 5 | **7** | One clear contribution now emerges; causal and generality claims still exceed evidence. |
| Frontier Leverage | 15% | 8 | **8** | Appropriate reuse of a pretrained VLM; no additional fashionable machinery needed. |
| Feasibility | 10% | 8 | **8** | Working implementation and active controls; runtime and queue assumptions need correction. |
| Validation Focus | 5% | 5 | **6** | Better targeted experiments, but memory attribution and diagnostic selection remain flawed. |
| Venue Readiness | 5% | 4 | **5** | Native endpoints remain incomplete, alongside substantive non-waiting issues. |
| **Weighted overall** | **100%** | **6.65** | **7.65** | **REVISE** |

**GAP:** The advance comes from correcting theorem scope, acknowledging established algebra, demoting unsupported memory claims, and simplifying the causal story. The remaining gap is chiefly evidence attribution and experimental identification. More modules would not close it.

Of the **five points deducted from Venue Readiness**, I attribute approximately **two to waiting for the existing full-volume evaluations** and **three to issues that waiting will not resolve**: misleading result attribution, an inadequately controlled memory claim, unresolved D2 fairness, and an overinterpreted diagnostic. This is a judgment decomposition, not a statistical estimate.

**The principal Round-1 corrections are accepted, with specific limits.**

| Round-1 concern | Round-2 ruling |
|---|---|
| Parallel-sum attribution and two-matrix optimality scope | **Resolved substantially.** The revised proposition is correct for fixed positive-definite second moments. |
| Odd/even partition presented as uniquely optimal | **Resolved.** It is one optimal partition; balancing is an engineering motivation. |
| Shared-factor “optimization saddle” | **Resolved substantially.** A rank restriction is the right interpretation. |
| Applying two-loop global optimality to `4×3` | **Resolved.** The ALS extension is explicitly heuristic. |
| Memory rank, conditioning, adapter-family disclosure | **Partially resolved.** Dimensions are corrected; recurrence and regularization details still differ from code. |
| Teacher image bank described as text concepts | **Resolved.** Its image-only nature is now correctly stated. |
| Quantile bimodality and classification-as-boundary evidence | **Resolved in the main claim.** New saturation/saddle interpretations introduce different unsupported causal statements. |
| Original versus portable Nodule discrepancy | **Unresolved.** The asserted TF32 root cause is not established. |
| D2 fairness and native-domain validation | **Planned, not completed.** The denominator explanation is also wrong. |
| Dense segmentation and memory contribution | **Pending**, with an additional cross-platform attribution limitation. |
| Recursive CLIP comparator and compression correction | **Accepted.** |
| Removing deployment skipping and demoting core thawing | **Accepted simplifications.** |

**The latest Stage-C evidence still does not establish the downstream outcome.**

At my last direct read, the local campaign snapshot was updated at **2026-12-12 09:08 PST**:

| Run | Latest recorded state | What it establishes |
|---|---|---|
| Lung S0 | **150 epochs, 37,500 steps; validating** | Training completed; full-volume result still pending. |
| Lung H_6x2 | **145 epochs, 36,250 steps; training** | No final comparison yet. |
| Hepatic S0 / H_6x2 | **5 epochs each; training** | Early execution evidence only. |
| Lung H_6x2_NoMem / H_4x3 | **1 epoch each; training** | Controls have genuinely started. |
| KiTS23 CoM | Preparation exists; no training endpoint present | Queued/prepared, not completed. |

There was still no `LUNG_150EP_NATIVE_BENCHMARK.json` in the inspected output directory. Sources: [Lung S0](/Users/moon/.gemini/antigravity/scratch/superaris-workspace/outputs/engineer/com-loop-stagec/Lung_S0_150ep.json), [Lung H](/Users/moon/.gemini/antigravity/scratch/superaris-workspace/outputs/engineer/com-loop-stagec/Lung_H_6x2_150ep.json), [control telemetry](/Users/moon/.gemini/antigravity/scratch/superaris-workspace/outputs/engineer/com-loop-stagec/lung-controls/Lung_H_6x2_NoMem_150ep.json).

The latest **matched** Lung comparison remains epoch 145:

| Diagnostic | S0 | H_6x2 |
|---|---:|---:|
| Patch-validation pseudo-Dice | 0.820199 | 0.807097 |
| Training loss | −0.854475 | −0.839945 |
| Validation loss | −0.633991 | −0.627243 |
| Mean pre-clip gradient norm | 0.336986 | 0.400783 |

The pseudo-Dice difference is **−1.310 pp**. At epoch 140 it was only **−0.134 pp**. All 30 common logged checkpoints have matching recorded training and validation streams.

This supports a persistent training-fit difference with noisy patch-validation differences. It does **not** identify the cause or predict the final patient-level Dice/NSD difference.

The quoted epoch-45–75 averages, **81.58% versus 79.84%**, are reproducible. They are interval averages, not an uninterrupted lead: H loses at epochs 45 and 70. Likewise, “gradient norm stayed 1.64× higher” should not be presented as a constant trajectory fact; the latest matched ratio is approximately **1.19×**.

**One evidence-attribution error must be removed immediately.**

The proposal uses **KiTS23 +3.04 pp Mean FG / +6.28 pp small-tumor improvement** to support decisive superiority over a parameter-matched shallow model.

Those values belong to **`E2_V2_150ep − S2a_0.1A_150ep`**, not CoM-Loop. The [verbatim comparison JSON](/Users/moon/.gemini/antigravity/scratch/superaris-workspace/outputs/engineer/stage3-reaudit/step1_frozen_comparison.json) names those endpoints explicitly. It reports:

- Mean FG: **+3.0439 pp**, Wilcoxon \(p=5.846\times10^{-8}\).
- Small tumor: **+6.2766 pp**, with its own different \(p\)-value.

This is legitimate **historical motivation for recurrence**. It is not evidence that the current 97.88M CoM model beats an equal-parameter shallow control. Correcting that attribution requires no new experiment—just stop transferring the result between methods.

**The folding mathematics is sound, but the accompanying interpretation needs two corrections.**

The revised construction correctly eliminates \(C\), reduces the problem to approximating \(\Delta L_\parallel\), and attains the rank-\(2r\) spectral tail through two rank-\(r\) residuals. This matches [the solver](/Users/moon/.gemini/antigravity/scratch/superaris-workspace/experiments/loop-v2/com_loop/fold.py:36).

Two statements still overreach:

1. **Rank \(r\) versus \(2r\) does not mean “forfeiting half the recoverable spectral energy.”** Energy depends on singular values. Nor are equal-rank shared and independent factorizations automatically equal in parameter cost; the actual `SharedLarge` baseline uses larger ranks to approximately match storage.
2. **REPAIR is channelwise**, with a scale and offset for each channel at each visit. “Two-scalar REPAIR” is misleading unless explicitly qualified as two scalars **per channel**.

The theorem remains a useful constructive result. Its novelty should stay attached to this folding formulation and its empirical utility, without implying that classical parallel-sum algebra or arbitrary odd/even partitioning is newly discovered.

**D2-v2 remains an unexecuted correction, and its proposed denominator explanation is false.**

The inspected D2 source still contains:

- The extra ridge inside the parallel-sum Cholesky.
- Separate reconstructed dense layer weights.
- Unequal nominal adapter budgets.
- CT-slice inputs for the 2D backbone.
- Visual feature agreement without a native image-text endpoint.

No revised D2-v2 result artifact was present.

More importantly, [`top_left()`](/Users/moon/.gemini/antigravity/scratch/superaris-workspace/experiments/loop-v2/com_loop_portable/run_staged_moats.py:442) returns **all eigenvalues**, although it truncates the returned singular vectors to `k`. The subsequent denominator is `sq.sum()`. Thus the reported rank-64 retention is relative to the **full returned spectrum**, not the top 128 values.

The observed ordering remains valid in the [current JSON](/Users/moon/.gemini/antigravity/scratch/superaris-workspace/outputs/engineer/com-loop-staged/STAGE_D_SECOND_BACKBONE_SPECTRUM_AND_FOLDING.json). For example:

- 3D Q/K retention at rank 64: **79.04% / 81.75%**; FC2: **33.89%**.
- 2D Q/K: **69.85% / 70.41%**; FC2: **30.31%**.

These support an empirical allocation hypothesis. They do not establish a uniquely medical, RoPE-driven anatomical law. Seeing similar ordering in 2D makes that distinction especially important.

**Minimum fix:** implement the already-scoped fair comparison or narrow D2 to a preliminary numerical probe. Report actual unique parameter counts; “exactly matched” and “greater than or equal to the budget” are different designs.

**The Nodule statistical framing improves, but the TF32 “root cause verified” claim must be withdrawn.**

The original benchmark explicitly disables CUDA matmul TF32. The inspected portable script neither sets nor records the asserted `allow_tf32=True`. PyTorch documents the matmul default as **False since 1.12**, separately from cuDNN’s default. Both Nodule training paths also use BF16 autocast, so “FP32 versus TF32 training” is an inadequate characterization. [PyTorch CUDA semantics](https://docs.pytorch.org/docs/2.10/notes/cuda.html#tensorfloat-32-tf32-on-ampere-and-later-devices)

Hardware, kernels, stochastic execution, and validation-selected checkpoints can plausibly explain discrepancies. That is not a verified single cause.

Acceptable current reporting is:

- Separate the original and portable results.
- State that their discrepancy remains incompletely attributed.
- Preserve the portable three-seed estimate: **+0.564 pp AUROC**, with the reported case-bootstrap interval **[−0.392, +1.619]**.
- Label that interval **conditional on the three trained seeds**. The implementation resamples cases and averages seed-specific differences; it does not resample training seeds.

Similarly, the memory contrast remains **+0.573 pp [−0.164, +1.352]**, with AUPRC **−0.364 pp**. Neither superiority nor statistical equivalence is established.

The CT-RATE losses are now reported more honestly. One remaining protocol discrepancy: the current JSON records **1,000 bootstrap draws**, whereas the revised validation section specifies 10,000. Distinguish performed analysis from planned analysis.

**The memory control is useful, but cannot yet carry the proposed binary claim gate.**

The [portable control implementation](/Users/moon/.gemini/antigravity/scratch/superaris-workspace/experiments/loop-v2/com_loop_portable/run_portable_pair.py:35) loads the **memory-trained Stage-B H checkpoint**, then replaces memory before downstream training. This tests:

> Does retaining the readout during downstream adaptation help, conditional on the existing Stage-B checkpoint?

It does not test a pipeline that never used memory.

There are three remaining limits:

- **Platform is confounded with memory status:** H runs on the RTX PRO 6000 platform; NoMem runs on RTX 4090. Matching streams and decoder initialization are valuable but do not make the full optimization trajectories bit-matched. The control code itself correctly labels these as cross-host contrasts.
- **“Dice or NSD improves” is too permissive.** Choose a primary endpoint and uncertainty criterion before inspecting final results. For a boundary claim, NSD is the appropriate primary evidence; Dice improvement alone does not establish boundary recovery.
- **Deleting a claim and deleting a component are different actions.** You can remove Claim 2 immediately. Calling the resulting pipeline “pure CoM-Fold” while retaining memory-trained conversion checkpoints requires an explicit qualification.

If Claim 2 remains central, a same-platform ON/OFF comparison is the clean remedy. If it is optional, the smaller remedy is to keep the present comparison exploratory and remove the causal boundary claim.

The writer’s additional “zero-initialized bottleneck saddle” explanation is also unsupported. With random \(D\) and \(U=0\), the gradient of \(U\) is generally nonzero; only upstream gradients through \(U\) initially vanish. Integrated learning-rate totals across different tasks do not identify a common saddle-escape point.

**The two-branch probe is a reasonable bounded investigation, but its current decision rule is not scientifically sufficient.**

I accept its useful restrictions: wait for the unchanged primary endpoint, use a read-only diagnostic, preserve S0, and run at most one additional ablation. **It is not currently a module kitchen sink.** Its risk is selecting a favored explanation from weak diagnostics.

For the existing gate, with \(a=0.35\),

\[
\delta_a(z)=\frac{a(e^z-1)}{e^z+a},
\qquad
\delta_a'(z)=\frac{(a-\delta_a)(1+\delta_a)}{1+a}.
\]

Using the newly read epoch-145 quantiles:

| Quantity | Median gate | 90th-percentile gate |
|---|---:|---:|
| Existing \(\delta\) | 0.336906 | 0.349256 |
| Existing derivative | 0.012967 | 0.000744 |
| Attenuation relative to derivative at zero | ≈20× | ≈349× |
| \(\tanh(z/2)\), at the **same logit** | 0.945558 | 0.996854 |
| Derivative increase from this replacement | ≈4.08× | ≈4.22× |

Thus:

- The saturation observation is real.
- Replacing the gate does **not** recover hundreds-fold gradient magnitude at those same logits.
- It substantially changes the forward function: a median extrapolation coefficient near **0.337 becomes 0.946**.
- Preserving \(\delta(0)=0\) does not preserve a trained Stage-B checkpoint’s function.
- The threshold \(\delta>0.335\) corresponds to roughly **17.5×**, not necessarily \(>20×\), attenuation relative to the zero-logit slope.

Saturation alone does not show that larger positive extrapolation reduces loss. Measure the upstream derivative with respect to \(\delta\): at saturated locations, does the objective actually favor increasing it? A fixed-batch comparison of unchanged versus released-gate outputs/losses can also expose a harmful immediate function jump.

For the shared-core branch:

- Negative per-visit gradient cosine demonstrates conflicting contributions, **not automatically excessive Adam updates**.
- A large global norm does not establish that the shared core caused it.
- **Halving the adaptive update after clipping does not directly relieve clipping pressure on decoder or adapter gradients.** The claimed clipping remedy does not follow from the intervention.

The candidate update remains legitimate as a hypothesis:

\[
C_{t+1}=(1-\eta_t\lambda)C_t
-\frac{\eta_t}{2}\operatorname{AdamDirection}(g_C).
\]

But simply setting a parameter group’s learning rate to \(\eta_t/2\) also halves its ordinary AdamW decay. Preserve the displayed decay explicitly if that is the intended experiment.

**Minimum repair to the decision rule:**

1. Define how per-visit contributions are isolated and aggregated across the fixed batches; keep the full computational paths intact.
2. Measure effective shared-core update size and its contribution to clipping, alongside gradient agreement.
3. For the gate branch, require evidence that saturated locations favor larger extrapolation, not merely high saturation frequency.
4. Include **neither branch** and **ambiguous evidence** outcomes. Do not force every deficit into one of two causes.
5. Fix the starting checkpoint and training budget in advance; report any selected experiment as exploratory after the primary result.

This is a prospective conditional investigation informed by already-seen telemetry. It should not be described as a preregistered confirmation of a previously unseen mechanism.

**Several reproducibility details still contradict the “1-to-1 code fidelity” claim.**

These are inexpensive documentation corrections:

- **Memory recurrence:** code sets \(f_1=h_1\) and invokes memory only on visits \(2,\ldots,R\). The proposal currently describes an update beginning at visit 1, despite having only \(R-1\) embeddings. Include the `[-12,12]` logit clamp and non-affine functional LayerNorm. [Implementation](/Users/moon/.gemini/antigravity/scratch/superaris-workspace/experiments/loop-v2/com_loop/com_model.py:58)
- **Alignment population:** the raw teacher-cache manifest says **658 training patients**, not 355; 682 bank rows include 24 held-out audit rows, with **657 valid keys per training query**.
- **Alignment loss:** code uses global cosine against a tangent-shifted target, **0.5 KL + 0.1 local cosine**. “Pooled cosine + tangent focal loss + KL” obscures the actual objective. [Loss](/Users/moon/.gemini/antigravity/scratch/superaris-workspace/experiments/loop-v2/com_loop/aligncom.py:19)
- **Anchored shrinkage:** applies to \(A,B,D,U\), not every memory parameter. Loop embeddings remain outside that anchored group. The corrected terminology is welcome; “100% unchanged optimizer protocol” for the compressed model is still too strong.
- **Parameter accounting:** `97,875,675` is the three-class segmentation count, not the visual VLM branch count.

The direct audit gives:

| Configuration | Encoder | Three-class segmentation | Encoder + visual projector/pooler |
|---|---:|---:|---:|
| H_6x2 | 96,670,080 | 97,875,675 | 99,696,768 |
| H_4x3 | 85,003,488 | 86,209,083 | 88,030,176 |

The last column excludes the text encoder. The proposal’s `86,214,043` also needs correction. [Parameter audit](/Users/moon/.gemini/antigravity/scratch/superaris-workspace/outputs/engineer/com-loop/stage_a_folding_audit.json)

Pre-merging visit-specific \(C+B_kA_k\) can preserve compressed **disk storage** while expanding resident inference weights. It is not evidence of simultaneously retaining physical sharing, memory savings, and eliminating adapter overhead. A fused implementation is presently a deployment possibility, not a measured result.

Runtime language also remains optimistic. H’s recorded Stage-B duration is approximately **775 seconds**, but teacher-cache construction adds **253 seconds** and Stage A approximately **80 seconds**. “Under 15 minutes” fits the alignment stage, not this combined measured conversion path. The current Lung run has already taken over five hours; a **45-minute full 150-epoch ablation** is not supported by these measurements.

**Remaining actions, ranked by the minimum needed to resolve them:**

| Priority | Owner | Required action |
|---|---|---|
| **CRITICAL** | Writer | Remove CoM attribution of historical E2 KiTS gains; withdraw “TF32 root cause verified” and the false top-128 denominator explanation. |
| **CRITICAL** | Engineer | Finish and report the already-running native full-volume endpoints, including negative results and patient-level uncertainty. |
| **CRITICAL** | Both | Scope memory to the actual downstream deletion experiment; choose a primary claim endpoint and resolve the cross-platform limitation or keep the result exploratory. |
| **IMPORTANT** | Both | Repair the diagnostic’s causal logic, preserve an inconclusive/no-ablation outcome, and remove “unique physical switch” language. |
| **IMPORTANT** | Engineer + writer | Execute the scoped fair D2 comparison, or retain only the narrower preliminary numerical claim. |
| **IMPORTANT** | Writer | Correct recurrence, loss, training population, parameter denominators, bootstrap count, and runtime boundaries. |
| **IMPORTANT—operational** | Main + engineer | Reconcile the still-listed A6000s Hepatic wave with the active 3090 run and remaining budget. The current queue still orders Lung → Hepatic → KiTS23. |

**Simplification opportunities:** keep CoM-Fold as the sole established contribution; treat memory as optional empirical support; retain frozen-core alignment as a simplification candidate without presuming its downstream equivalence. Remove causal anatomy explanations that are not needed to motivate the clinical problem.

**Modernization opportunities: NONE.** The foundation-model reuse is already appropriate.

**Drift warning:** the research objective is preserved. The remaining narrative drift is substituting historical-model gains for current evidence and treating observed spectral or gate behavior as established anatomical or optimization causality. Medical relevance can rest on report-free conversion and native volumetric transfer without those assertions.

**Memory update for the next round:** accepted—two-matrix construction, classical attribution, physical sharing, corrected memory dimensions, image-bank identity, and a cleaner contribution hierarchy. Unresolved—native endpoints, memory attribution, portable-run reconciliation, D2 fairness, and diagnostic validity. Newly established—historical E2 results were reused as CoM support; D2 uses a full-spectrum denominator; the TF32 default assertion is unsupported; the proposed gate replacement substantially changes the inherited function.

**Final verdict: REVISE for MICCAI and CVPR/ICLR.** The direction remains promising and merits completion. Finished Stage-C results alone will not satisfy the READY gate; the non-waiting corrections above remain necessary.