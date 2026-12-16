# Round 2 Final Manuscript Audit — CoM-Fold

**Overall verdict: Reject as written, with a credible path to acceptance after revision.**

| Venue | Readiness | Verdict |
|---|---:|---|
| MICCAI | **5.5/10** | Borderline |
| ICLR | **4.5/10** | Reject |

The underlying research is considerably stronger than the current manuscript’s claim discipline. The central mathematical contribution and the principal equal-budget retrieval results survive adversarial scrutiny. Several factual and statistical errors prevent submission in its present form.

## 1. Executive summary

### 中文

**核心方法成立，主要实验结果可信，但当前文稿尚未达到可直接投稿标准。**

CoM-Fold 的异方差二阶矩加权、共享核消元与 rank-\(2r\) 闭式解具有明确的方法创新。500 步等预算实验、SharedCov 消融、四档压缩率、Uni3D-L 跨领域迁移，以及双 GPU 训练显存优势均得到原始数据支持。

本轮发现三项关键问题。均衡池实际包含 **49 例 CT-RATE 训练数据**，与正文零使用声明冲突。两个医学底座复用了同一批 24 例留出病例。RRG 最终 256 例包含用于比较训练步数的全部 64 例。另有显著性夸大、参数表错误及基线归因不充分。

建议保留后验循环化作为唯一主线，撤下普适性压缩优势、全面超越教师和 scaling law 的表述。**优先修稿，MICCAI 首投。**

### English

The two-visit weighted reconstruction result is mathematically sound. The strongest empirical contribution is the substantial improvement over matched recurrent initialization baselines after only 500 report-free updates.

The principal submission risks are incorrect data provenance, overstated statistical conclusions, and insufficient separation between architectural effects and optimization effects. The evidence supports a strong post-hoc loopification paper. Claims of universal dominance and clinical equivalence exceed that evidence.

---

## 2. Numerical and statistical integrity

I independently inspected all requested benchmark files, the manuscript, the strategic audit, and additional calibration, training, segmentation and scaling records.

| Audit target | Finding |
|---|---|
| `.aris/claims.json` | **274/274** recorded values located in their cited sources |
| Table 2 | Four COLIPRI ratios and reported cosine values verified |
| Table 3 | **222/222** performance values match at printed precision |
| Table 4 | **80/80** scaling performance values match |
| Table 5 | Report-generation metrics, counts and printed CIs match |
| Table 6 | Principal results match, with one rounding error and one ranking error |
| Table 7 | **72/72** primary scores and standard deviations match |
| Table 8 | Principal hardware measurements match, with protocol-label errors |
| Retracted results | No identified retracted endpoint reused in the principal tables |

The claims ledger is accurate where populated. Its coverage is incomplete. A successful value-presence check does not establish that every manuscript assertion has the correct interpretation, denominator or experimental provenance.

### CT-RATE cohort separation — verified

The manuscript correctly separates the three evaluation suites.

| Evaluation suite | Volumes | Patients | Unique findings | H6 ZS18 | H6 C→R / R→C R@10 |
|---|---:|---:|---:|---:|---:|
| RadGenome | 1,564 | 1,304 | 1,505 | 80.21 | 49.74 / 52.29 |
| `valid_fixed all` | 3,039 | 1,304 | 1,505 | 80.50 | 53.44 / 54.42 |
| `valid_fixed paper` | 1,551 | 1,294 | 1,493 | 81.24 | 55.83 / 58.47 |

The paper-protocol cohort sizes agree with the [COLIPRI authors’ evaluation clarification](https://huggingface.co/microsoft/colipri/discussions/6).

One important distinction remains. These are overlapping evaluation protocols. They do not constitute three independent clinical replications.

### Principal paired comparisons — verified

The master JSON stores competitor-minus-H6 differences. I reversed both the point estimates and interval endpoints to obtain the manuscript’s H6-minus-competitor direction.

**CT-RATE 3,039, percentage-point differences, paired 95% CIs**

| Comparator | CT→Report R@10 | Report→CT R@10 |
|---|---:|---:|
| RRT-SVD | **+16.91 [14.97, 18.90]** | **+11.43 [9.34, 13.58]** |
| SharedCov | **+6.35 [5.05, 7.69]** | **+4.58 [2.94, 6.25]** |
| Iso-CoM | **+7.34 [5.96, 8.72]** | **+5.65 [3.92, 7.38]** |
| SharedLarge | **+0.79 [0.20, 1.39]** | +0.47 [−0.45, 1.38] |
| Pruned11 fair-LR | **+7.01 [5.52, 8.55]** | **+4.52 [2.76, 6.30]** |
| Concertina-3D | **+50.44 [47.99, 52.92]** | **+44.45 [41.81, 47.11]** |
| SVD-LLM LoRA-500 | −1.91 [−2.82, −1.02] | −0.66 [−1.85, 0.52] |
| Full teacher | −2.80 [−3.82, −1.80] | −0.80 [−2.08, 0.45] |

Sources include the [master benchmark](outputs/engineer/com-loop-p01c/CTRATE_FULL3039_MAINTABLE_BENCHMARK.json) and [Concertina benchmark](outputs/engineer/com-loop-b2026/CONCERTINA_3D_BENCHMARK.json).

**The RRT-SVD and SharedCov results are strong, correctly signed and publication-worthy.**

---

## 3. P0 — Submission-blocking corrections

### P0.1 — Incorrect provenance of the 1,596-volume scaling experiment

[§4.3, line 166](NARRATIVE_REPORT.md#L166) explicitly claims zero CT-RATE scans.

The [frozen pool](outputs/engineer/distill-scaling/top_frozen.json) and [actual 8,000-step endpoint](outputs/engineer/distill-scaling/H6_top_8000_s8000.json) establish otherwise.

| Source | Unique volumes |
|---|---:|
| TotalSegmentator | 500 |
| COVID | 305 |
| AMOS | 269 |
| KiTS | 268 |
| Hepatic | 163 |
| **CT-RATE** | **49** |
| Lung | 42 |
| **Total** | **1,596** |

The CT-RATE cases account for **982 of 32,000 training exposures**. The [ingestion record](outputs/engineer/distill-scaling/ctrate_train.json) identifies `train_fixed`.

This is a factual manuscript error. I found no evidence that these were validation scans.

**Required revision:** Disclose all seven sources, identify the CT-RATE training split, document separation from evaluation patients, and describe the experiment as in-domain-inclusive image-only scaling.

The 658-patient, 500-step primary comparison remains intact.

### P0.2 — Inflated holdout denominators and unsupported four-backbone unanimity

[Abstract and §4.1](NARRATIVE_REPORT.md#L111) claim 48/48 medical CT patients and 24/24 wins per backbone.

Direct comparison establishes that:

- COLIPRI and nnFoundationViT use **the same 24 patient IDs**.
- The four COLIPRI compression ratios reuse those 24 patients.
- The 288/288 paired wins are genuine repeated comparisons across 24 cases, four ratios and three competitors.
- The CLIP evidence does not establish a corresponding 24/24 SharedCov comparison.
- The [clean folding audit](outputs/engineer/com-loop-clean/stage_a_clean_folding_audit.json) also identifies these cases as the basis for selecting the H6 initialization.

The defensible statement is **48/48 model–patient comparisons across 24 unique medical patients**, plus 24/24 separate Uni3D objects.

The holdout represents internal selection and diagnostic evidence. The downstream CT-RATE evaluation provides the stronger independent validation.

### P0.3 — RRG checkpoint selection overlaps the final evaluation

The [32-case pilot](outputs/engineer/com-loop-scale/nnf_rrg_pilot.json), [64-case scaling evaluation](outputs/engineer/com-loop-scale/nnf_rrg_scaling.json), and [256-case final evaluation](outputs/engineer/com-loop-scale/NNF_RRG_N256_BENCHMARK.json) are nested.

All 64 cases used to favor 1,500 over 3,000 steps occur in the final 256.

I independently subtracted the recorded subset keyword counts from the final totals.

| Encoder | Reported F1, N=256 | Remaining F1, N=192 |
|---|---:|---:|
| Official | 47.08% | 46.67% |
| CoM-Fold | **49.11%** | **48.03%** |
| RRT-SVD | 45.98% | 46.07% |

The direction survives exclusion. The teacher advantage decreases from +2.03 to **+1.36 pp**.

The reported 256-case intervals are correctly transcribed.

- CoM versus teacher F1 is **+2.03 [−1.12, +5.11] pp**.
- CoM versus RRT F1 is **+3.13 [−0.19, +6.45] pp**.
- All three CoM-versus-teacher metric intervals contain zero.

**Required revision:** Treat the 256-case result as descriptive, report the remaining 192 cases separately with paired uncertainty, and remove claims of established equivalence or superiority.

The repeated-report counts are accurate. The causal assertion that template collapse artificially inflates ROUGE remains unproven.

“Zero retraining” also needs qualification. The projector and decoder are frozen, while the visual encoder receives 1,500 updates.

### P0.4 — Universal significance claims exceed the evidence

The abstract and [line 154](NARRATIVE_REPORT.md#L154) claim significant dominance across all recurrent and pruning competitors.

Counterexamples include:

- SharedLarge R→CT on 3,039 and 1,551, with intervals crossing zero.
- SharedLarge ZS18 and LP18 on 1,564, with intervals crossing zero.
- Pruned11 fair-LR ZS18 on 1,551, **+0.17 [−0.09, +0.43] pp**.
- Eleven significance stars in the 1,564 columns for fair-LR pruning, tuned RRT and Concertina lack corresponding paired intervals in the cited benchmark records.

The point estimates are correct. Restrict significance claims to explicitly verified endpoints and remove or substantiate those eleven stars.

### P0.5 — The scaling headline contradicts Table 3

[Contribution 3](NARRATIVE_REPORT.md#L36) claims that the scaled model surpasses the teacher and official SVD-LLM LoRA across classification and retrieval.

| 3,039 evaluation | ZS18 | C→R | R→C |
|---|---:|---:|---:|
| Teacher | 80.75 | 56.24 | 55.22 |
| SVD-LLM LoRA-500 | 80.70 | 55.35 | 55.08 |
| H6, 1,596 × 8,000 | **80.90** | 55.71 | 55.02 |

The scaled model still trails the teacher in both retrieval directions and trails SVD-LLM LoRA in R→CT. On 1,551, its R→CT score equals the LoRA result.

The comparison also changes data composition, bank composition, calibration and learning-rate horizon simultaneously.

The [strategic audit](notes/STRATEGIC_AUDIT_ASTRA_WRITER.md#L17) correctly recommended removing scaling as a primary contribution.

**Delete “scaling law.”** Preserve the experiment as descriptive evidence of recoverability under an expanded budget.

---

## 4. P1 — Mathematical rigor and methodological positioning

### 4.1 Proposition 1 survives scrutiny

The core elimination is correct. With \(D=\Delta W-(R_2-R_1)\), the reduced objective is

\[
\mathcal J_{\min C}
=\operatorname{tr}(DPD^\top),
\qquad
P=(H_1^{-1}+H_2^{-1})^{-1}.
\]

The feasible residual differences span matrices of rank at most \(2r\), and the disjoint singular-subspace construction achieves the weighted Eckart–Young optimum.

The implementation in [fold.py](experiments/loop-v2/com_loop/fold.py#L35) agrees with the derivation. The clean H6 audit records a maximum relative optimality gap of approximately \(1.16\times10^{-15}\).

**This is the manuscript’s strongest theoretical contribution.**

Two corrections are necessary.

1. Proposition 2 requires \(r>0\) and \(\operatorname{rank}(\Delta W)>r\) for the displayed strict inequalities. Otherwise equality can occur.
2. The odd/even partition guarantees the rank constraints and optimum, but it does not guarantee equal adapter norms. Factor balancing is a separate operation.

The theorem concerns local weighted linear reconstruction. It does not prove downstream representation dominance.

### 4.2 SharedCov succeeds as the decisive control

The [SharedCov benchmark](outputs/engineer/com-loop-sharedcov/SHAREDCOV_BENCHMARK.json) properly controls the rank allocation, split construction, parameter count and distillation budget.

Its improvement survives 500 steps. That directly strengthens the heteroscedastic-moment contribution.

The SharedLarge comparison cannot independently identify the effect of disjoint splitting. [The implementation](experiments/loop-v2/com_loop/com_model.py#L16) changes both parameter sharing and projection ranks. The strategic audit’s objection remains valid.

### 4.3 Novelty against the nearest literature

| Prior work | Independent assessment |
|---|---|
| [RRT, ICLR 2025](https://arxiv.org/abs/2410.20672) | Establishes recurrent conversion, averaged cores and layerwise SVD-LoRA initialization. CoM-Fold contributes the joint weighted two-visit solution and increased residual-difference capacity. |
| [RetroRec, COLM 2026](https://arxiv.org/abs/2511.07384) | Establishes pretrained-model retrofitting through copied layers, input injection and recurrence scheduling. CoM-Fold addresses a distinct reconstruction problem. Report the `r2` result alongside `r4` because `r2` matches the teacher’s logical depth. |
| [Concertina, arXiv:2611.18113](https://arxiv.org/html/2611.18113v1) | Closest architectural threat. Adjacent grouping, first-layer anchoring, rank-64 corrections and learned per-token gates are genuine. The weighted free-core solution remains distinguishable. |
| [SharVeT, ACL 2026](https://aclanthology.org/2026.acl-long.2213/) | Already establishes similarity-aware parameter sharing, adaptive allocation and lightweight refinement. Its shared parameterization deserves accurate treatment. |
| [SVD-LLM, ICLR 2025](https://arxiv.org/abs/2403.07378) | Already establishes activation whitening and layerwise closed-form updates. The novelty lies in optimizing a common dense core jointly across visits. |
| [SPECTRE, CVPR 2026](https://arxiv.org/abs/2511.17209) | Relevant volumetric foundation-model context, with self-supervision and paired-report alignment. It is not a direct post-hoc folding competitor. |

**Novelty assessment — 7/10.** I found no specific prior paper among the examined sources that already presents the complete unequal-moment, free-core rank-\(2r\) construction.

#### Concertina requires a fairer interpretation

The [local protocol](outputs/engineer/com-loop-b2026/CONCERTINA_3D_BENCHMARK.json) uses all 500 updates for warmup, ending at \(3\times10^{-4}\). Its monitored holdout cosine peaks at **0.9407 at step 53**, then deteriorates to approximately 0.8130.

The original paper uses 500 warmup steps within a substantially longer distillation schedule.

The measured endpoint is valid. Attributing its collapse exclusively to first-layer anchoring is unjustified.

Use “Concertina-3D adaptation,” replace the unsupported “RampLoRA” attribution with the paper’s actual gated correction mechanism, and disclose the schedule sensitivity. A matched-schedule control would materially improve ICLR readiness.

---

## 5. Cross-domain and multi-ratio assessment

### Four-ratio Pareto — verified and strong

| Saving | CoM-Fold pooled cosine | SharedCov | Iso-CoM | RRT-SVD |
|---|---:|---:|---:|---:|
| 24.93% | **0.9846** | 0.9546 | 0.9471 | 0.8970 |
| 32.91% | **0.9718** | 0.8766 | 0.8707 | 0.8080 |
| 40.93% | **0.9521** | 0.7849 | 0.8030 | 0.7135 |
| 49.32% | **0.8975** | 0.6042 | 0.6285 | 0.6109 |

I reconstructed all 288 within-budget paired comparisons from the [individual case scores](outputs/engineer/com-loop-sharedcov/COLIPRI_MULTIRATIO_STEP0_PARETO.json). All favor CoM-Fold.

The **+29.33 pp** maximum advantage is correct.

The cross-budget comparison between 73.03M CoM-Fold and 108.17M RRT-SVD needs qualification. Their pooled difference is only **+0.052 pp**, with 13/24 case wins. My paired bootstrap gives approximately **[−1.95, +2.02] pp**.

The stronger defensible result is comparable initial pooled fidelity with 35.14M fewer parameters.

### Uni3D-L — convincing generalization with one incorrect star

The [Uni3D benchmark](outputs/engineer/com-loop-uni3d/UNI3D_L_COMFOLD_BENCHMARK.json) supports the cross-domain result.

| Step-500 difference versus teacher | Estimate | Paired 95% CI |
|---|---:|---:|
| ModelNet40 ZS | +0.28 | [−0.69, +1.26] |
| ScanObjectNN 2,890 ZS | **+4.15** | **[+2.80, +5.50]** |
| ScanObjectNN 581 ZS | +1.20 | [−1.72, +4.30] |
| ScanObjectNN 581 LP | +1.20 | [−0.86, +3.44] |

The full 2,890-object zero-shot result is statistically convincing. The smaller transfer split should remain separately identified.

The three-seed ScanObjectNN fine-tuning advantage is genuine as a point estimate, **91.91% versus 91.11%**. An exploratory paired seed-level \(t\)-interval is approximately **[−0.09, +1.69] pp**. The abstract’s significance wording overreaches.

Remove the ModelNet40 SharedCov Step-500 star in Table 7. The raw interval is **[0.000, 1.823] pp**.

---

## 6. Clinical transfer, 2D limitations and efficiency

### Segmentation

I recomputed the combined Dice intervals from the reported per-case results using 10,000 paired bootstrap draws, resampling within each fold with seed 17. These intervals are conditional on the trained checkpoints.

| Dataset | Teacher | H6 | Difference | 95% CI |
|---|---:|---:|---:|---:|
| HepaticVessel, two folds | 67.92 | 68.23 | +0.31 | [−0.37, +1.08] |
| KiTS23, two folds | 87.16 | 86.32 | −0.83 | [−1.78, −0.09] |
| Lung, three seeds | 74.17 | 72.23 | −1.95 | [−5.46, +0.79] |

The Lung interval is the repository’s reported paired estimate.

The manuscript honestly reports the KiTS23 and Lung gaps. The HepaticVessel headline should describe higher observed means on both folds without claiming established superiority.

The KiTS23 small-tumor analysis, `case_00417` tumor-to-cyst rate of 95.08%, exploratory exclusion result, and distinction between zero missed Masses and three missed Tumors are verified.

The Memory ablation differences also agree with the raw files. All three corresponding Dice intervals cross zero, so its downstream benefit remains suggestive.

### 2D CLIP

The limitation is substantively honest.

- CoM-Fold exceeds SharedFactor on all eight reported comparisons with positive paired intervals.
- CIFAR-100 trails SVD-LLM by **17.94 pp**.
- Flickr30k I2T R@10 trails by **13.90 pp**.
- The 2D versus 3D evidence supports an observed boundary. One shallow CLIP backbone cannot establish a general depth-dependent architectural law.

### Hardware efficiency

The central memory claim is sound.

| GPU | H6 D0 peak | SVD-LLM peak | Saving |
|---|---:|---:|---:|
| Blackwell | 16,513.8 MiB | 17,566.6 MiB | **1,052.8 MiB** |
| Ada | 16,535.0 MiB | 17,586.5 MiB | **1,051.5 MiB** |

The eager inference non-speedup is correctly disclosed. On Ada, SVD-LLM is faster across all three measured workloads. B4 inference also uses more memory with H6 D0 than with both alternatives.

Table 8 requires four corrections.

- The dual-GPU benchmark uses BF16, while the [P1-4 compiled benchmark](outputs/engineer/com-loop-p14/P1_4_D0_E2E_BENCHMARK.json) uses FP16.
- Inference uses \(192^3\) inputs and training uses \(160^3\) crops.
- The P1-4 summary entries use wall-clock medians, while the dual-GPU rows use CUDA-event medians.
- The compiled 2.1% Lung improvement is a single whole-cohort timing observation.

Replace “bit-exact” with numerical equivalence. The CPU verification records a nonzero maximum FP32 logit difference of \(4.77\times10^{-6}\).

The 23.98-minute conversion figure is independently reproducible from the recorded stage durations.

---

## 7. P2 — Exact manuscript corrections

| Location | Required correction |
|---|---|
| Table 1, Uni3D-L | Seven projections with ranks `(16,16,32,32,32,32,48)`, including split SwiGLU |
| Table 1, CLIP | Ranks `(16,16,32,32,48,48)` and **55,967,232** retained parameters, including REPAIR |
| Table 1, nnFoundationViT | Calibration uses **96** CTs. Reconcile the core and adapter subtotals, whose difference currently exceeds the actual parameter reduction by 158,976 |
| §3.3 | SVD-LLM uses heterogeneous projection ranks 190–191 and 388–389 across the twelve compressed blocks. Remove the uniform rank-252 description |
| Table 3, SharVeT | **96,500,189** encoder parameters before absorption and **96,454,080** after absorption |
| Table 3 caption | Twenty displayed arms, seventeen with full 3,039/1,551 evaluation |
| Table 6, KiTS23 Fold-0 | Remove H6’s unrestricted `#1 compressed` label. H4 scores 87.24 versus H6’s 86.92 |
| Table 6, KiTS23 Fold-1 | SharedLarge difference rounds to **−0.94**, with CI [−2.22, −0.01] |
| Table 6 source references | Use `HEPATIC_FOLD0_FOLD1_150EP_BENCHMARK.json` and `HEPATIC_NOMEM_150EP_CLEAN_NATIVE_BENCHMARK.json` |
| §4.8 | Report all audit categories and qualify the coverage of later experiments |
| §5 | Use approximately **1.03 GiB** for 1,052.8 MiB and specify the cohort for pathology-specific AUROC losses |

The [training audit](outputs/engineer/training-audit/TRAINING_CURVE_AUDIT.md) confirms 200 runs, 176 canonical runs and zero recorded NaN/Inf events. Its canonical breakdown is 137 PASS, 33 WARN and 6 FAIL. I verified that all six failure flags correspond to completed 300-step Nodule trajectories incorrectly tested against a 500-step expectation.

There is no basis for treating those six flags as training crashes.

The clean split audit also verifies its stated 25 comparisons and 3,590-file inventory. Its documented scope excludes original Nodule patient linkage and does not independently certify every later scaling experiment.

---

## 8. Final Area Chair recommendation

The paper should center its contribution on the following result.

> CoM-Fold converts pretrained volumetric Transformers into physically shared recurrent encoders through a closed-form, activation-weighted rank-\(2r\) reconstruction. On COLIPRI, it reduces encoder parameters by 32.91% and improves bidirectional CT-RATE R@10 over equal-budget RRT-SVD by 16.91 and 11.43 percentage points after 500 report-free updates. A matched SharedCov control confirms the contribution of heterogeneous activation moments.

That statement is supported by the evidence.

**MICCAI:** Correct the P0 findings, preserve the segmentation trade-offs and lead with the medical conversion problem. I would reassess such a revision around **7/10, Weak Accept**.

**ICLR:** Correct the same issues, formalize the theorem’s conditions and strengthen the Concertina optimization control. The current evidence supports a plausible **6–7/10** revision.

**Final decision:** Hold submission for revision. No wholesale experimental restart is warranted. The principal results survive the audit, and the most consequential corrections concern evidence interpretation and reporting.

*Audit scope was the supplied repository snapshot, raw benchmark records and primary literature. I performed independent numerical and bootstrap checks without modifying project files or rerunning GPU training.*