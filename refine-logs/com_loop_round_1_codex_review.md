**OVERALL SCORE: 6.65/10 — REVISE. MICCAI: REVISE. CVPR/ICLR: REVISE. Nightmare submission verdict: NOT READY.**

The implementation contains a credible compression method. Its strongest evidence supports **harmonic folding as an effective initializer**. The evidence does not yet establish decisive downstream superiority, boundary-preserving memory, or the broader “universal spectral law” narrative.

I directly inspected the requested Python implementations and all six JSON files. During this review, Stage-D completed and its second-backbone JSON arrived; both are included below. At the final read, Lung `S0` was at epoch 140 and `H_6x2` at 135; the final `LUNG_150EP_NATIVE_BENCHMARK.json` was absent. Matched comparisons below therefore stop at epoch 135.

**CALIBRATION: none.** No human-curated good/bad reference set was supplied. These are rubric-based judgments, not acceptance probabilities.

| Dimension | Weight | Score | Assessment and minimum correction |
|---|---:|---:|---|
| Problem Fidelity | 15% | **8** | Genuine parameter compression and report-free transfer address the anchor. Downstream superiority remains unproven. |
| Method Specificity | 25% | **7** | Executable architecture and objectives exist, but the narrative misstates the memory bottleneck, regularization, and theorem scope. |
| Contribution Quality | 25% | **5** | The initializer is promising; mathematical novelty and anatomical explanations are overstated. **CRITICAL:** distinguish established algebra, the folding construction, and empirical hypotheses. |
| Frontier Leverage | 15% | **8** | Reusing a pretrained multimodal teacher without paired reports is appropriate. Additional fashionable components would weaken the focus. |
| Feasibility | 10% | **8** | The principal pipeline runs. Cost estimates and claimed deployment benefits need correction. |
| Validation Focus | 5% | **5** | Useful controls exist, but memory attribution, seed uncertainty, and equal-budget generality remain incomplete. **CRITICAL:** resolve these within the existing experiment blocks. |
| Venue Readiness | 5% | **4** | Final dense endpoints and defensible mechanism claims are missing. **CRITICAL:** complete native evaluation and rewrite claims around observed evidence. |

Weighted calculation:  
\(0.15(8)+0.25(7)+0.25(5)+0.15(8)+0.10(8)+0.05(5)+0.05(4)=6.65.\)

**GAP:** The gap is between a useful, implementable compression result and a causally supported paper. More modules will not close it. Correct mathematical scope, honest uncertainty, matched controls, and completed native segmentation results can.

**The folding mathematics is substantially correct, within a narrower scope than the story claims.**

For fixed positive-definite input second moments \(H_i=L_iL_i^\top\), the relevant problem is

\[
\min_{C,\;\operatorname{rank}(R_i)\le r}
\sum_{i=1}^{2}\|(W_i-C-R_i)L_i\|_F^2.
\]

Eliminating \(C\) gives

\[
C^*=\big[(W_1-R_1)H_1+(W_2-R_2)H_2\big](H_1+H_2)^{-1},
\]

and, writing \(\Delta=W_2-W_1\),

\[
\min_C J
=\|[\Delta-(R_2-R_1)]L_\parallel\|_F^2,\qquad
L_\parallel L_\parallel^\top
=H_1(H_1+H_2)^{-1}H_2.
\]

The implementation constructs this parallel-sum factor and takes the leading \(2r\) left singular directions. Its negative-even/positive-odd residual allocation realizes the truncated approximation while giving each residual rank at most \(r\). That supports global optimality **for this fixed-moment, two-matrix quadratic problem**. [fold.py](/Users/moon/.gemini/antigravity/scratch/superaris-workspace/experiments/loop-v2/com_loop/fold.py:36)

Necessary qualifications:

- **Parallel sum itself is established mathematics.** Cite Anderson–Duffin; identify the contribution as its application and constructive solution for this folding problem. [Original parallel-sum paper](https://www.sciencedirect.com/science/article/pii/0022247X69902005)
- **Odd/even allocation is one optimal partition.** Any suitable partition of the retained \(2r\) singular components into two sets of size \(r\) attains the same quadratic optimum. An additional advantage of alternating components needs evidence.
- **A shared-factor rank ceiling is not automatically an optimization saddle.** The audited `SharedLarge` solver solves its constrained approximation. “Escapes an ALS saddle” requires evidence about the relevant optimization landscape or failed solver trajectory.
- **The theorem does not establish optimality of the nonlinear transformer, REPAIR-adjusted outputs, or downstream loss.**
- **The \(4\times3\) model uses three alternating center updates.** It does not inherit the two-loop global-optimality guarantee.
- The collected matrices are **uncentered second moments with ridge**, not centered covariances.

The raw Stage-A numbers support the numerical implementation. Maximum recorded normalized objective gaps are \(7.11\times10^{-16}\) for independent odd/even and \(1.02\times10^{-15}\) for `SharedLarge`. However, the denominator is **total spectral energy**, not the optimal residual itself, and this check precedes deployment rounding and REPAIR. [Stage-A JSON](/Users/moon/.gemini/antigravity/scratch/superaris-workspace/outputs/engineer/com-loop/stage_a_folding_audit.json)

Two reporting corrections matter:

- `0.972561` is the mean across the 160³ and 192³ evaluations; **192³ alone is `0.972408`**.
- At 192³, independent odd/even wins **23/24** patients against each alternative. The story’s `22/24` and `24/24` are not those single-resolution counts.

These 24 patients are excluded from fitting but used to select the folding candidate. Call them a **selection/validation set**, not an untouched final test. The implementation extracts fixed crops, so “192³ whole-volume” also needs correction. [folddata.py](/Users/moon/.gemini/antigravity/scratch/superaris-workspace/experiments/loop-v2/com_loop/folddata.py:24)

**The Signed Readout Memory formula matches the intended bounded residual readout, but its implementation and interpretation need correction.**

The actual gate is

\[
z=U\,\mathrm{SiLU}\!\left(D\,\mathrm{LN}([\;h-f,\;h+e_k\;])\right),
\qquad
\delta=\frac{0.35(e^z-1)}{e^z+0.35},
\qquad
f_{\rm new}=h+\delta(h-f).
\]

The code uses **\(D:1728\rightarrow32\)** and **\(U:32\rightarrow864\)**. It is not a rank-48 gate. Including its loop identity vector, the two-loop gate has exactly **83,808 parameters**, approximately **0.0856% of the quoted 97.876M segmentation model**. Its bounded range and zero-output initialization are correct. [com_model.py](/Users/moon/.gemini/antigravity/scratch/superaris-workspace/experiments/loop-v2/com_loop/com_model.py:58)

Further distinctions:

- The gate depends on **both the current state and trajectory difference**, not just \(\delta(h^{(2)})\).
- Memory affects the terminal readout; it does not replace the state passed through the next core loop.
- Negative values interpolate toward the earlier state; positive values extrapolate along the difference. These algebraic facts do **not** establish anatomical boundary recovery or equivalence to another transformer iteration.
- Three quantiles cannot demonstrate a bimodal distribution.
- The model also contains **6,248,448 low-rank factor parameters**. Present two trainable component families—depth-specific residual factors and memory—not “only 83.8K additional trainable structure.”

**Stage-D gives a consistent AUROC trend for memory, but no decisive validation.**

The completed JSON reports the following AUROC percentages. I independently recomputed all nine principal AUROCs from the saved logits; maximum discrepancy was \(1.11\times10^{-16}\). [Completed Stage-D JSON](/Users/moon/.gemini/antigravity/scratch/superaris-workspace/outputs/engineer/com-loop-staged/STAGE_D_NODULE_MULTISEED_AND_MEMORY_ABLATION.json)

| Model | Seed 17 | Seed 29 | Seed 43 | Mean ± sample SD |
|---|---:|---:|---:|---:|
| Official S0 | 90.790 | 90.412 | 90.806 | **90.669 ± 0.223** |
| H_6x2 | 91.406 | 91.686 | 90.609 | **91.234 ± 0.559** |
| H_6x2 Memory OFF | 91.108 | 91.120 | 89.755 | **90.661 ± 0.785** |
| H_4x3 | 91.406 | 90.466 | 90.091 | **90.655 ± 0.677** |

| Contrast | Mean AUROC difference | JSON 95% interval |
|---|---:|---:|
| H_6x2 − S0 | **+0.564 pp** | **[−0.392, +1.619] pp** |
| H_6x2 − Memory OFF | **+0.573 pp** | **[−0.164, +1.352] pp** |

The defensible conclusion is: **memory improves AUROC directionally across all three seeds, with unresolved uncertainty**.

Important caveats:

1. **The interval is conditional on the three trained models.** `paired_multiseed_ci` resamples cases, computes each seed’s metric, and averages them. It never resamples seeds. This is not a hierarchical case-and-seed bootstrap. [Bootstrap implementation](/Users/moon/.gemini/antigravity/scratch/superaris-workspace/experiments/loop-v2/com_loop_portable/run_staged_moats.py:336)
2. A separate, illustrative seed-only paired \(t\)-interval also crosses zero: approximately **[−0.118, +1.263] pp** for memory and **[−1.266, +2.394] pp** against S0. Three seeds provide weak information about the training distribution.
3. There are still **310 test examples, including 64 positives**. Repeating training does not create additional independent patients.
4. Memory’s secondary metrics are mixed: mean **AUPRC −0.364 pp** and **balanced accuracy −0.015 pp** versus OFF.
5. OFF is created by loading the memory-trained aligned checkpoint and then replacing memory before downstream training. This is a useful **downstream deletion ablation**, but not a complete “memory absent throughout conversion and transfer” experiment. [Ablation construction](/Users/moon/.gemini/antigravity/scratch/superaris-workspace/experiments/loop-v2/com_loop_portable/run_staged_moats.py:145)
6. Nodule classification does not test preservation of dense anatomical boundaries.

The original single-seed `+1.921 pp` result is real in its own JSON, but the new three-seed result is **+0.564 pp**. Keep these runs separate and reconcile the portable seed-17 difference before treating them as one replication series. [Original Nodule JSON](/Users/moon/.gemini/antigravity/scratch/superaris-workspace/outputs/engineer/com-loop/NODULE_COM_LOOP_BENCHMARK.json)

**CT-RATE supports strong retention with measurable losses.**

| Endpoint | Official | H_6x2 | Difference, pp | Paired 95% CI, pp |
|---|---:|---:|---:|---:|
| ZS18 AUROC | 80.273 | 80.312 | +0.038 | [−0.130, +0.203] |
| LP18 AUROC | 84.444 | 84.132 | −0.311 | [−0.535, −0.076] |
| CT→report R@10 | 51.598 | 49.808 | −1.790 | [−3.115, −0.508] |
| Report→CT R@10 | 53.688 | 52.159 | −1.528 | [−2.734, −0.353] |

These values come directly from the [CT-RATE JSON](/Users/moon/.gemini/antigravity/scratch/superaris-workspace/outputs/engineer/com-loop/CTRATE_COM_LOOP_BENCHMARK.json).

LP18 and both retrieval intervals exclude zero. “Near-lossless” can be an explicitly quantified engineering description; **statistical equivalence has not been established**. A 3-pp noninferiority assertion also needs the specified test and confidence convention: the reported two-sided CT→report interval extends below −3 pp.

`G16` shows that this alignment recipe can preserve retrieval in an uncompressed parameterization. It does **not** identify all remaining loss as an unavoidable “physical compression tax”: capacity, parameterization, initialization, and optimization differ.

The `682`-row bank is a bank of **teacher image embeddings**, with held-out and same-patient entries masked. It is not a text concept bank. The report-free claim is supported; “682 concepts” is misleading. [viewcache.py](/Users/moon/.gemini/antigravity/scratch/superaris-workspace/experiments/loop-v2/com_loop/viewcache.py:35)

**The Lung trajectories show healthy adaptation with a modest fitting deficit; they do not diagnose excessive proximal regularization.**

| Matched epoch | S0 pseudo-Dice | H_6x2 pseudo-Dice | H − S0 | H factor/memory drift |
|---|---:|---:|---:|---:|
| 110 | 83.939% | 84.214% | +0.275 pp | 0.181785 |
| 125 | 84.760% | 83.270% | −1.491 pp | 0.183422 |
| 130 | 83.388% | 82.353% | −1.035 pp | 0.183680 |
| 135 | 81.237% | 80.837% | −0.400 pp | 0.183861 |

Sources: [S0 telemetry](/Users/moon/.gemini/antigravity/scratch/superaris-workspace/outputs/engineer/com-loop-stagec/Lung_S0_150ep.json), [H_6x2 telemetry](/Users/moon/.gemini/antigravity/scratch/superaris-workspace/outputs/engineer/com-loop-stagec/Lung_H_6x2_150ep.json).

The comparison has meaningful controls: matching decoder initialization, training and validation stream records through all common recorded epochs, and the same native schedule. At epoch 135, successful updates are 33,738 versus 33,736; the small AMP-skip difference is disclosed, not evidence of a major budget imbalance.

The forensic diagnosis is:

- **Neither model is collapsing.** Losses improve and gradients remain finite.
- **H fits the training objective less well.** At epoch 130, losses are −0.853410 versus −0.866986. That is compatible with constrained capacity or optimization interference; it does not establish superior generalization through anti-overfitting.
- **Pseudo-Dice is noisy patch validation.** Both models fluctuate together. It cannot replace patient-level native-volume Dice, NSD, and missed-lesion evaluation.
- **Two core uses produce one accumulated gradient and one optimizer update.** There is no second application of AdamW decay merely because the core executes twice.
- **Summed gradients do not imply doubled Adam updates.** Adaptive normalization, visit correlations, and clipping matter. A blind \(1/2\) gradient hook is not a principled correction.
- **The drift metric excludes the core.** It aggregates `A`, `B`, `Memory.D`, and `Memory.U`. It cannot establish a shared-core plateau.
- **The anchor is the loaded Stage-B checkpoint**, captured at downstream training start—not the original Stage-A SVD tensors.

The implemented regularization is

\[
\theta_{t+1}
=(1-0.05\eta_t)\widetilde{\theta}_{t+1}
+0.05\eta_t\theta_{\mathrm{start}},
\]

after the Adam update, with ordinary AdamW decay disabled for those parameters. This is a decoupled anchored shrinkage step. It is not an Adam-preconditioned L2-loss gradient or an exact proximal operator, and matching the coefficient `0.05` does **not** establish equal function-space regularization against S0. [native_train.py](/Users/moon/.gemini/antigravity/scratch/superaris-workspace/experiments/loop-v2/com_loop_stagec/native_train.py:78)

At epoch 135, its per-step coefficient is only \(7.33\times10^{-7}\), about **0.0183% shrinkage over 250 steps** absent task updates. The falling learning rate is an immediate explanation for slowing drift. A penalty-induced restriction remains a hypothesis.

The gate also changes over training: its tenth percentile moves from approximately −0.283 at epoch 25 to −0.042 at epoch 135, while its median remains near +0.336. This is evidence of predominantly positive extrapolation with a negative tail, **not demonstrated persistent boundary-memory specialization**.

Finally, parameter savings are not equivalent to peak VRAM savings. These runs report approximately **11,348 versus 11,103 MiB allocated**, only **2.15% lower** for H despite 32.68% fewer model parameters. Sixteen block executions plus residual projections and memory also do not imply identical FLOPs.

**The sharpest zero-bloat refinement to consider is separating shared-core plasticity from depth-specific plasticity.**

The structural issue worth testing is that one core must accommodate different depth-specific gradients, while the existing residual factors already provide a place for visit-specific adaptation.

After the unchanged 150-epoch benchmark finishes, my single candidate would be:

\[
C_{t+1}=(1-\eta_t\lambda)C_t
-\frac{\eta_t}{2}\operatorname{AdamDirection}(g_C),
\]

while retaining the existing factor, memory, decoder, schedule, and loss settings. This halves the **adaptive shared-core step**, preserving the original decay contribution and adding no parameters.

**This is a falsifiable candidate, not a diagnosed cure.** First measure per-visit gradient agreement and core-versus-factor effective weight changes on a small fixed training batch. If those measurements do not support harmful shared-core movement, do not introduce it. The present aggregate telemetry cannot determine the optimal multiplier.

Keep the original matched-recipe result as the primary comparison and label this separately as a method-side optimization ablation. Preserve the official S0 recipe. Do not import pretrained-forward residual scaling from another method without checking that it preserves the inherited function; published loop-scaling results depend on their parameterization. [Loo-P scaling discussion](https://arxiv.org/html/2611.36567v1)

Explicitly reject extra bridges, boundary decoders, task routers, additional teachers, larger memory banks, simultaneous loss additions, and stacking this optimizer change with proximal annealing or gate-range tuning. None follows from the current diagnosis.

**Moat D2 provides preliminary generality evidence, with important limits.**

The newly completed [D2 JSON](/Users/moon/.gemini/antigravity/scratch/superaris-workspace/outputs/engineer/com-loop-staged/STAGE_D_SECOND_BACKBONE_SPECTRUM_AND_FOLDING.json) reports:

| Backbone/probe | Mean | Collinear | Attention-heavy odd/even | CoM |
|---|---:|---:|---:|---:|
| COLIPRI, Nodule-volume pooled cosine | 0.92994 | 0.99466 | 0.99567 | **0.99674** |
| 2D CLIP ViT-B/16, CT-slice pooled cosine | 0.20726 | 0.87434 | 0.88460 | **0.90465** |

This is useful: the ordering survives another pretrained backbone. It does not yet establish general compressed VLM retention because:

- The 2D inputs are axial/coronal/sagittal CT slices mapped to three channels, rather than a native natural-image evaluation.
- Evaluation measures visual feature agreement, not text alignment, zero-shot accuracy, or retrieval.
- The implementation writes reconstructed dense weights into separate layers. It tests folding numerics, **not physical parameter sharing** on that backbone.
- The rank-allocation comparison is not budget matched: **5.161M versus 4.731M** nominal adapter parameters in 2D, and **6.248M versus 5.944M** in 3D.
- The collinear nominal count does not represent savings from actually sharing its common factor.
- D2 adds an extra ridge directly to the parallel-sum matrix before factorization. Its numerical objective therefore differs slightly from the exact Stage-A theorem. [D2 implementation](/Users/moon/.gemini/antigravity/scratch/superaris-workspace/experiments/loop-v2/com_loop_portable/run_staged_moats.py:453)

The new rank-64 energies also differ markedly from the headline historical values: 3D Q/K are approximately **79.0%/81.7%**, and `fc2` is **33.9%**. Different data and spectral definitions can explain this; they must be documented. The ordering is supported here, but the numerical values are not universal constants.

**Simplification opportunities:** retain CoM-Fold as the dominant contribution; keep memory as a provisional supporting component; move deployment window skipping out of the causal method story. The almost identical frozen-core and thawed-core CT-RATE results also make core thawing a legitimate deletion question, rather than an indispensable ingredient.

**Modernization/generalization opportunities:** the method already uses an appropriate foundation-model primitive. Strengthen D2 using the same second backbone, correct preprocessing, an equal-parameter folding comparison, and one native VLM endpoint. Broad claims that the spectrum is an intrinsic property of 3D RoPE require architecture/pretraining controls; otherwise narrow the language.

**Drift warning:** the central problem is preserved, but the narrative drifts when it treats several point-estimate “wins” as decisive superiority, Nodule classification as boundary evidence, visual cosine as multimodal preservation, or an optional deployment optimization as proven speedup for this checkpoint. Renaming seven ingredients as “implementation details” does not remove their causal burden.

One literature correction is essential. Recursive CLIP’s **72.5%** comparator is its distilled nonrecursive reference, not the DFN teacher. Its six-block model uses **43.65M versus 86.19M visual parameters**, roughly 49.4% visual compression. Consequently, comparing its ImageNet drop with CoM’s CT AUROC drop cannot establish “best retention, without exception.” [Recursive CLIP methods and results](https://arxiv.org/html/2610.34563v1)

The full-volume 150-epoch protocol is well motivated: COLIPRI explicitly evaluates a 37,500-iteration short schedule and discusses the downstream normalization/spacing shift. Preserve that protocol while reporting any project-specific deviations precisely. [COLIPRI Appendix C.6](https://arxiv.org/html/2510.15042v3)

| Priority | Owner | Round-2 action | Evidence required to resolve it |
|---|---|---|---|
| **CRITICAL** | Writer `w1:p3` | Correct theorem scope, novelty attribution, memory dimensions, regularization terminology, and comparative claims. | Revised equations and claims matching the executable implementation. |
| **CRITICAL** | Engineer `w1:p2` | Complete the existing native segmentation evaluations. | Final patient-level Dice/NSD, paired intervals, and missed-lesion results; no inference from pseudo-Dice. |
| **CRITICAL** | Both | Downgrade memory to provisional support. | Dense-task ON/OFF evidence for a boundary claim, or deletion of that claim. Correctly scoped case/seed uncertainty. |
| **IMPORTANT** | Engineer | Reconcile original versus portable B2 seed-17 results. | Concrete account of model construction, initialization, stochastic layers, kernels, and resulting protocol differences. |
| **IMPORTANT** | Engineer + writer | Make D2’s comparison fair and its conclusions narrow. | Equal actual parameter budgets; distinguish dense reconstruction from shared deployment; one native-domain endpoint. |
| **IMPORTANT** | Engineer | Diagnose shared-core adaptation before modifying it. | Per-visit gradient agreement and effective-update measurements; at most the single conditional refinement above. |
| **MINOR** | Writer | Correct cosine aggregation, patient win counts, crop terminology, parameter-count denominators, and runtime estimates. | Consistent tables sourced from the corresponding raw artifacts. |

**Memory update for Round 2:** physical sharing and the two-matrix folding construction withstand this inspection. Remaining objections are unsupported anatomical interpretation, inconclusive memory/superiority statistics, unequal regularization geometry, incomplete native dense endpoints, and overstated D2 generality. Stage-D completion resolves missing-run status; it does not resolve those scientific objections. The older `READY` state belongs to a different proposal and does not acquit this one.