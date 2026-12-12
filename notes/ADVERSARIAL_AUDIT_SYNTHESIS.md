# Multi-Round Three-Agent Adversarial Audit Synthesis (`Elastic-Loop COLIPRI`)

- **Date**: 2026-12-10 PST
- **Jury Composition**:
  1. `engineer` (`w1:p2`, Codex `GPT-6.2-Astra xhigh`): Source-code, checkpoint tensor, 98-case paired statistical, timing, and cache forensics — [ADVERSARIAL_AUDIT_R1.md](../.aris/workbench/outputs/engineer/ADVERSARIAL_AUDIT_R1.md) & [ADVERSARIAL_AUDIT_R2.md](../.aris/workbench/outputs/engineer/ADVERSARIAL_AUDIT_R2.md)
  2. `writer` (`w1:p3`, AGY `Gemini 4 Carbon High`): `result-to-claim` & `research-review` Area-Chair critique — [ADVERSARIAL_AUDIT_R1.md](../.aris/workbench/outputs/writer/ADVERSARIAL_AUDIT_R1.md)
  3. `Independent Zero-History AC Reviewer` (fresh isolated `research` subagent `e1d93b58`): Round-1 independent audit + Round-2 cross-examination arbitration

---

## 1. Executive Verdict: Has the Idea Preliminarily Worked?

> **Unanimous 3-Agent Verdict: `PARTIAL GO — Strictly 1 of 3 Pillars Preliminarily Proven`**
> - **Pillar 1 (Weight-inherited half-parameter cyclic recurrence closes the 15ep 3D segmentation depth gap on KiTS23)**: **PRELIMINARILY PROVEN (`65%` complete)** — `S1c-L16` (`73.67M`, `-49.3%` params) achieves **`76.56%` Mean FG / `63.58%` Tumor**, beating `S2a-L8` (`73.47M`, `67.68% / 52.00%`) by **`+8.883 pp` FG** (`95% CI [+6.37, +11.77]`, Wilcoxon $p = 1.26\times 10^{-11}$, `82/0/16` W/T/L) and **`+11.573 pp` Tumor** (`[+8.06, +15.57]`, $p = 5.87\times 10^{-10}$, `74/4/20` W/T/L), while **matching (NOT surpassing)** 15ep `145.3M` `S0-L16` (`75.71% / 63.68%`, `ΔFG = +0.850 pp [-0.94, +2.67]`, $p = 0.297$).
> - **Pillar 2 (Real volumetric inference speedup / zero-recompute anytime early exit)**: **UNPROVEN (`0%`)** — `E2` has 0 runs; `S1c-L16` ran slower than `S0` (`482.1 s vs 344.6 s` on contended GPU 1 + extra ops), and `S1c`'s legacy `L8` schedule in `e1_models.py` was **not** a reusable tensor prefix of `L16` (`-10.02 pp` FG drop, `18/98` zero-overlap tumor cases).
> - **Pillar 3 (`Loop-Once, Transfer-Many` multi-task VLM & cross-organ transfer)**: **UNPROVEN (`0%` positive task metrics; pure-Python CXR-BERT tooling unlocked)** — `cos_proj = 0.9058` is 100% confounded by `λ = 0.1` vs `0.0` in `S0/S2a`; KiTS23 `1mm` `E0` zero-shot VLM is coin-flip even for official `COLIPRI-CRM` (`51.52%` AUROC); flagship thoracic `CT-RATE valid_fixed` (`2mm 192³`) and `MSD Task06_Lung / Task08_HVS` have 0 runs.
> - **150-Epoch Convergence Risk**: **UNTESTED HIGH-PRIORITY GATE** — at 3,750 steps (15ep), 50-case `Cyst+ Dice` is `2.21%–2.66%` across all arms vs `53.26%` at 150ep (`S0 = 87.414%` FG); historical `H1 Shared Tail` won `+7.33 pp` Tumor at 15ep and reversed at 150ep (`case_00417` tumor→cyst collapse).

---

## 2. Verified Factual & Code Forensics Ledger (Retractions & Corrections Applied)

| Audit Item | Consensus Status | Verified Forensic Facts | Mandatory Correction |
|---|---|---|---|
| **Data & Evaluation Integrity** | 🟢 **VERIFIED** | 391 train / 98 val zero overlap; exact byte match on `sample_stream_sha256 = 845c706b...`, `case_manifest_sha256 = 1d6308cc...`, `3e832aa70307` final checkpoint, and 294 raw `eval_cases/case_*.json`. | Keep as verified empirical anchor. |
| **`S1c-L16` vs `S2a-L8` (15ep)** | 🟢 **SIGNIFICANT** *(pending clean attribution)* | Mean Δ `+8.883 pp` FG (paired median `+3.096 pp`, CI `[+6.372, +11.765]`, $p=1.26\times 10^{-11}$); Tumor `+11.573 pp` (paired median `+3.832 pp`, CI `[+8.059, +15.566]`, $p=5.87\times 10^{-10}$); `≤4cm` Tumor (`n=60`) `+14.730 pp` (`[+9.60, +20.20]`); whole-volume bg FP voxels `-56.8%` (`1.83M vs 4.23M`). | Keep; run Gate-1 de-confounding controls (`Arm A`, `Arm B`) to isolate pure cyclic recurrence from `0.1·A`, bridges, and `1/3` hooks. |
| **`S1c-L16` vs `S0-L16` (15ep)** | 🟡 **PARITY ONLY** | Mean Δ `+0.850 pp` FG (paired median `+0.180 pp`, CI `[-0.935, +2.672]`, $p=0.297$); Tumor `-0.099 pp` (`[-2.617, +2.406]`, $p=0.802$); `Kidney+Masses` loses `72/98` cases (paired median `-0.163 pp`); `S0` leads on boundary recall (`89.23 vs 88.01%`), `≤4cm` tumor (`55.26 vs 54.14%`), and zero-overlap tumor patients (`5/98 vs 7/98`). | **RETRACT** "beats/surpasses `S0`"; claim **15ep parity ("matches `145.3M` `S0` at `-49.3%` params")**. |
| **`S1c` Code vs `FINAL_PROPOSAL.md`** | 🔴 **MISMATCHED** | In `e1_models.py`, `S1c` inherited `PhaseODE`: `+171,072` 3 rank-32 bridges (`up` norms `0.755–0.903`) + `41,472` logical LNs (`+27,648` net over 4 core LNs) + `13` `δ/η` scalars (`+198,733` net params vs `S2a`). Also, `L8` (`[3]|[6,9]|[11]`, `β=4,2,4`) was **NOT a tensor prefix** of `L16` (`[3,6,9,11]×3`, `β=1,1,1`), and `L10` (`1.5` cycles) ran instead of `L12`. | **RETRACT** claim that `S1c` already validates the bridge-free prefix-nested spec; build true prefix-nested `E2-Clean` (`β≡1`, `0` bridges, `0` `δ/η`, `+27.6K` net per-visit `norm1/norm2` + `1.73K` gate = `+29.4K` net) in Gate 1. |
| **`S1c` (Cyclic) vs `S1` (Staged) & Budget** | 🔴 **DEBUNKED** | `S1` led `S1c` online val at Steps 1250/1875/2500 and timed out at Step `3,625/3,750` (`3,065 s` cap), whereas `S1c` raised `arm_limit_seconds` to `7,200 s` (`6,315 s` active = `105.25 min`). | **RETRACT** "Cyclic beats Staged in accuracy" and "55-min matched wall-clock"; justify Cyclic strictly via **zero-recompute tensor prefix-nesting**. |
| **Teacher Anchor Cache (`1/3,750` hits)** | 🟢 **ROOT CAUSE SOLVED** | `stage3-s1c-train/cache` pointed to `stage2/cache/e1_train_targets/27f4533e...` (which had 1 step before `S1c` and **now holds all `3,750/3,750` steps = `53.47 MiB`**, bit-identical `max_abs_diff = 0` to `stage2-inductor-retry`'s `3,646` steps). Note: `e1_train.py` hashes all of `e1_models.py` into cache tag. | Reuse `stage2/cache/e1_train_targets/27f4533e...` as read-through cache in a separate Stage-3 module (preserving step RNG reset position) for `3,750/3,750` hits at 0 precompute cost. |
| **Tier-0 Gaussian Blender Rule** | 🟡 **CRITICAL IMPLEMENTATION RULE** | `predict_case` blends **3-channel pre-Sigmoid logits** weighted by the 3D Gaussian kernel and accumulates Gaussian weights in the denominator (`engineer` R2 §一.4). Also `stage2/e2_models.py` is legacy (`Coda` in prefix, post-decode gate) and must NOT be reused. | Emit `[-8.0, -8.0, -8.0]` pre-Sigmoid logits on Tier-0 skipped windows **while accumulating Gaussian denominator weights** (never `[0,0,0]` logits). |

---

## 3. Reconciled Minimal High-ROI 3-Gate Experiment Roadmap

### Gate 1 (`~2.2 h` Wall-Clock on 2 Verified IDLE `A6000s` GPUs, `0 GB` Download) — De-Confounding + Code-Clean Prefix-Nested `E2-Clean` + Idle-GPU Speedup
1. **Track 1A — Single-Variable De-Confounding Controls (`0` new Stage-I alignment; `3,750/3,750` cached teacher `e_T`)**:
   - **`Arm A` (`S2a-L8 + 0.1·A`, `~22 min`)**: Isolates `0.1·A` on shallow `L8` (`A − S2a`) and establishes fair `λ=0.1` shallow VLM baseline.
   - **`Arm B` (`S2a-init 3× Cyclic Core, L16, shared LN, 0 bridges, 0 δ/η, 0 hook, λ=0.1`, `~42 min`)**: **`B − A` proves pure 3× cyclic recurrence under identical weights, identical parameter count, identical `λ=0.1`, and zero hooks/bridges**.
   - **`S0-L16 + 0.1·A` (`~37 min`)**: Eliminates asymmetric-loss confounding vs `145.3M` full fine-tuning on both 3D segmentation parity and `CT-RATE` VLM retention.
2. **Track 1B — True Spec-Matched `E2-Clean` (`L8/L12/L16` Bit-Exact Prefix + 2-Output Pre-Coda Gate)**:
   - **Stage-I v2 (`1,000` steps, `~22 min`)**: Bridge-free, `δ/η`-free, `β ≡ 1`, discrete per-visit `norm1/norm2` (`+27,648` net params initialized from layers `2..13`) + `1,730`-param Pre-Coda Gate (`+29,378` net = `0.040%`), uniform `r ∈ {1(L8), 2(L12), 3(L16)}` with consistent post-Coda alignment (`Coda(h_{2+4k}) → T15`).
   - **Stage-II `E2-Clean` (`3,750` steps, `~45 min` w/ cached `e_T`)**: Single shared `h_6` prefix forward (`L16 + 0.5·L8 + 0.2·Gate(h_6.detach()) + 0.1·A`, post-backward `p.grad.div_(3)`). *(Pre-registered fallback: ONLY if bridge-free `Fixed-L16` drops `> 1.5 pp` vs `76.56%`, run `+171K` rank-32 inter-cycle bridges at `k ∈ {4,8[,12]}` with `β ≡ 1` [preserving 100% `h_6` prefix] as an explicit Table-3 ablation.)*
   - **Idle-GPU Interleaved 98-Case Benchmark (`~20 min` on 1 exclusively idle GPU)**: Warmed-up interleaved `S0` vs `E2-Clean Fixed-L16` vs `2-Tier (Tier-0 + L16)` vs `3-Tier (Tier-0 + L8 + L16)` (`route-all-deep` bit-verified against `Fixed-L16` first).
   - **Gate-1 Pass Bar**: `B − A ≥ +4.0 pp` FG (pure cyclic proof); `E2-Clean 3-Tier` achieves **`≥ 1.40×` real end-to-end 98-case speedup over same-GPU `S0` at `≤ 0.5 pp` FG drop** (`≤ 7/98` zero-overlap tumor patients).

### Gate 2 (`~1.5 h` Wall-Clock, `< 25 GB` `/data2` Streaming) — Pillar 3 `COLIPRI` (`arXiv:2510.15042`) Multi-Task Validation
- Score `Official CRM (145M)`, `KiTS23-tuned S0 (λ=0)`, `KiTS23-tuned S0 + 0.1·A`, `Stage-I Loop-Once (L8/L12/L16)`, and `Stage-II E2-Clean` on **`CT-RATE valid_fixed`** (`1,304` chest CTs, `2mm 192³`: 18-class Zero-Shot AUROC + 18-class Linear Probe + Report↔CT `R@1/5/10`), plus transfer `Stage-I Loop-Once` to **`MSD Task06_Lung`** (`8.5 GB`, COLIPRI Table D.3).

### Gate 3 (`~3.3 h` Wall-Clock on 2 GPUs, `0 GB` Download) — Seed-17 `150-Epoch` (`37,500`-Step, 8-View) Cyst-Awakening Survival Check
- Run `E2-Clean (150ep, seed 17)` ‖ `S2a + 0.1·A (150ep, seed 17)` against existing `S0 (150ep, seed 17 = 87.414% FG / 80.995% Tumor / 53.26% Cyst+)`, verifying `case_00417` tumor→cyst stability and `≥ +4.0 pp` FG over 150ep shallow control before 3-seed (`17, 29, 43`) scaling.
