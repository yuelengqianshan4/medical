# `CoM-Loop` Phase-1 Decisive Execution Spec (`6×2` vs `4×3` Folding + `Stage-I` VLM + `CT-RATE` 3 Tasks + `NoduleMNIST3D`)

> **User Authorization**: 2026-12-12 01:20 PST (“好，继续实验吧，遇到问题及时调用其他角色一起检索讨论，希望你这次不要再走歧路”).
> **Canonical Reference**: [notes/COMPRESSED_LOOP_SURPASS_PLAN.md](COMPRESSED_LOOP_SURPASS_PLAN.md) + `engineer` [DEBATE_COMPRESSED_SURPASS_R4_FINAL.md](../.aris/workbench/outputs/engineer/DEBATE_COMPRESSED_SURPASS_R4_FINAL.md) + `writer` [DEBATE_COMPRESSED_SURPASS_R4_FINAL.md](../.aris/workbench/outputs/writer/DEBATE_COMPRESSED_SURPASS_R4_FINAL.md).
> **Supreme Goal**: Genuine parameter-reduced Post-Pretraining Looped COLIPRI (`CoM-Loop`, saving `33%–41%` parameters) **surpassing the `145.29M` Original (`Official_CRM / S0`) on MOST (`≥ 5/7`) downstream tasks** under 100% fair, matched-protocol, zero-leakage evaluation.

---

## Hard Safety & Anti-Detour Red Lines (Zero Exceptions)
1. **GPU & Storage**: **`A6000s` ONLY, Physical `GPU 1` (`00000000:B8:00.0`) ONLY** (`GPU 0` is busy with external processes — NEVER touch `GPU 0`!). `/` has only `48 GB` free (`98%` full): redirect **ALL** caches (`TMPDIR`, `TORCHINDUCTOR_CACHE_DIR`, `TRITON_CACHE_DIR`, `HF_HOME`, `XDG_CACHE_HOME`), checkpoints, and feature banks strictly to `/data2/primus-baseline/loop-v2/com_loop/` (`984 GB` free).
2. **Code Isolation & Pre-GPU Audit**: Put all new scripts in `/home/root123/ddw/primus-baseline/experiments/loop-v2/com_loop/` and immediately mirror them to local `outputs/engineer/com-loop/code/` right after CPU unit tests pass so `main` and `writer` can audit the live code in parallel. Never modify original baseline files or `.conda/envs/primus`.
3. **True Factorized Compression**: Store ONLY the $K \in \{6, 4\}$ shared dense core blocks + factorized `(A, B)` low-rank adapters (`Cx + B(Ax)` online). **NEVER** materialize/store 12 merged dense copies as model parameters; log `named_parameters()` unique tensor storage bytes and `mix_order_reduction(s)=False` for any compiled block.
4. **Live Loss & Anomaly Telemetry**: Log training losses (`total`, `fd_global`, `kl_682`, `fd_local`), clean-anchor `cos(z_S, t)`, memory gate `δ` quantiles (`p10/p50/p90`), and per-group gradient norms every **25 steps** to JSON and sync to local `outputs/engineer/com-loop/` at each milestone (`Stage A → Stage B1 → Stage B2 → Stage B3`). If NaN/Inf, loss divergence, or `24`-patient training-holdout cosine regression occurs, **STOP immediately** for `main + writer + engineer` co-diagnosis rather than wasting GPU hours!

---

## Stage-by-Stage Execution Plan (`≤ 125 min` Hard Cap on `GPU 1`)

### Stage A (`0–15 min`): `CoM-6x2` (`6` Layers × `2` Loops) vs `CoM-4x3` (`4` Layers × `3` Loops) Step-0 Folding & Unit-Test Gate
- **Data Split (Zero Validation Leakage)**: From the `682` unique zero-leakage training volumes (`391 KiTS / 241 Hepatic / 50 Lung`, physical HU `2mm RAS+ [-1,1]`), lock `seed=17`:
  - `24` training-fold holdout patients (`8 KiTS + 8 Hepatic + 8 Lung`, disjoint from R3/R4 probes) for pre-training folding & Stage-I health check ONLY;
  - `96` calibration patients (`32 KiTS + 32 Hepatic + 32 Lung`, `192³`, equal 1/3 organ weight) to compute the 48 uncentered activation second moments $H_\ell = G_\ell + 10^{-3}\frac{\text{tr}(G_\ell)}{d}I = L_\ell L_\ell^\top$.
- **Head-to-Head Step-0 Folding Candidates (`3`-step Alternating Covariance-Weighted Center $C_3$ + Whitened SVD + Per-Loop REPAIR `[s_k, b_k]`)**:
  1. **`CoM-4x3` (`86.21M`, `-40.67%` seg / `-40.16%` VLM image tower)**:
     - `Prelude[0,1] + Core_4×3 ([2..5],[6..9],[10..13]) + Coda[14,15]`, 12 per-layer 1D tensor sets, inverted heterogeneous ranks `Q/K/V/O/g/x/fc2 = 32/32/64/64/72/72/80` (`12.50M` LoRA), 3 REPAIR affine buffers, 2-step Loop-Aware Signed Readout Memory (`84.7K` params).
  2. **`CoM-6x2` (`~95M–97.7M`, `-32.7% to -34.8%` seg — User-Proposed 2-Loop Golden Operating Point)**:
     - `Prelude[0,1] + Core_6×2 ([2..7],[8..13], slot j merges {2+j, 8+j}) + Coda[14,15]`, 12 per-layer 1D tensor sets, 2 REPAIR affine buffers (after logical blocks `7` and `13`), 1-step Loop-Aware Signed Readout Memory between Loop-1 (`h_8`) and Loop-2 (`h_{14}`).
     - Test BOTH 2-layer single-difference factorizations under `≤ 97.9M` (`≥ 32.6%` reduction):
       - **`6x2-SharedB`**: Exploiting $\text{col}(W_1 - C), \text{col}(W_2 - C) \subseteq \text{col}(W_2 - W_1)$, share ONE column-orthonormal left factor $B_j \in \mathbb{R}^{d_{\text{out}}\times r}$ across the 2 loops ($R_{1,j} = B_j A_{1,j},\; R_{2,j} = B_j A_{2,j}$ solved closed-form in whitened metric) at inverted ranks `32/32/64/64/72/72/80` (`~96.1M`, **`-33.87%` saved**; or scaled `40/40/72/72/88/88/96` `~97.2M`, **`-33.1%` saved**);
       - **`6x2-IndepLoRA`**: Independent per-loop whitened SVD at budget-matched inverted ranks `24/24/40/40/48/48/56` (`97.05M`, **`-33.20%` saved**).
     - Lock the cleaner/higher-fidelity `6x2` variant on the `24`-patient training holdout (`160³` & `192³` `AttentionPool1D` cosine, per-organ median, worst decile) as **`H_6x2`**, alongside **`H_4x3`**.
- **Immediate Sync Milestone 1**: Sync `outputs/engineer/com-loop/code/` + `outputs/engineer/com-loop/stage_a_folding_audit.json` right after Stage A (`~15 min`) before/as Stage B teacher caching begins!

### Stage B1 (`15–27 min`): Deterministic Zero-Leakage Teacher Cache (`100%` Shared Across All Arms)
- Precompute and hash-lock on `GPU 1`:
  - `682`-patient teacher unit-vector memory bank $K \in \mathbb{R}^{682 \times 768}$ (`FP32`, `~2.1 MB`, with same-patient & duplicate-SHA exclusion mask);
  - `500 × B4 = 2,000` deterministic training views (`KiTS : Hepatic : Lung = 8 : 8 : 4` per 20 samples, `192³` physical HU, student `±2`-voxel 3D jitter vs unshifted teacher `t`), plus `2,000` paired `96³` (`12³` RoPE) tissue-filtered zoom teacher vectors `t_loc` and full-volume sub-grid readouts `t_sub`.

### Stage B2 (`27–95 min`): Controlled `Stage-I` Unlabeled VLM Alignment (`500 × B4` Updates Each, `AM = 0`)
- **Loss Function (Zero Intermediate `h14` AM, Zero `CT-RATE` Exposure)**:
  - Tangent focal anti-dilution target: $d = t_{\text{loc}} - t_{\text{sub}},\; u = d - (t^\top d)t,\; t^* = \text{normalize}(t + \alpha_{\text{focal}}\,\frac{u}{\max(1, \|u\|_2)})$ (set conservative $\alpha_{\text{focal}} = 0.05$ so max angle from clean teacher $\le 2.86^\circ$, protecting 1,505-way `R@10` while giving clear focal anti-dilution gradient!).
  - Total loss: $\mathcal{L} = \text{mean}\big[(1 - z^\top t^*) + 0.50\,\text{KL}(P_T \parallel P_S) + 0.10\,(1 - z_{\text{loc}}^\top t_{\text{loc}})\big]$ ($\tau = 0.07$, KL summed over valid non-self-patient keys, no $\tau^2$ attenuation).
- **4 Same-Stream Arms (Sharing Identical 2,000 Views, Optimizer Schedule `1..100` Frozen Core `lr=1e-4` → `101..500` `0.1×` Gentle Core `lr=1e-5`, Separate Grad Clip `1.0`)**:
  1. **`H_6x2` (`CoM-6x2`, `~96M`, `-33.9%` params)** — Primary Flagship candidate (`2` loops = `Fixed L16`);
  2. **`F_6x2`** — Branched from `H_6x2` Step-100 checkpoint with shared core $C_3$ kept **100% frozen** for steps `101..500` (tests whether `0.1×` core unfreezing helps or drifts retrieval);
  3. **`H_4x3` (`CoM-4x3`, `86.21M`, `-40.67%` params)** — Compact 3-loop candidate (`3` loops = `Fixed L16`);
  4. **`G16` (`145.29M` full 16-block unshared control with matched trainable LoRA/1D/readout budget & ΔC sharing)** — De-confounds adaptation recipe vs compressed loop architecture.
  *(Budget guard: measure exact sec/step over first 25 steps; if running all 4 exceeds the 125-min campaign cap, prioritize `H_6x2`, `F_6x2`, `H_4x3` first and run `G16` immediately in the remaining slot or Stage B2b — NEVER truncate any arm mid-schedule without matching step counts!)*

### Stage B3 (`95–120 min`): Decisive 4-Vote Benchmark Against `145.29M Official_CRM / S0`
1. **Official `CT-RATE` (`1,564` Volumes / `1,304` Patients / `1,505` Deduplicated `Findings_EN` Reports, Single-View `192³` `Fixed L16`, `0` TTA)**:
   - Evaluate `Official_CRM` (verified archive SHA `7e5c122c…`) vs `H_6x2`, `F_6x2`, `H_4x3` (and `G16`):
     - **Vote 1**: `ZS18` Macro AUROC (vs `Official_CRM` `80.273%`), plus `ZS16` (`81.34%`), `Lung nodule` (`67.815%`), `Pulmonary fibrotic sequela` (`66.328%`);
     - **Vote 2**: `5×5` Patient-Disjoint Nested-CV `LP18` Macro AUROC (vs `Official_CRM` `84.44%`, single `768-D` vector, `C ∈ {0.01, 0.1, 1, 10}` selected purely on inner folds);
     - **Vote 3**: Bidirectional `Findings_EN` Retrieval `R@10` (`Report→CT` vs `53.688%`, `CT→Report` vs `51.598%`), plus `B=1,000` patient-cluster paired bootstrap 95% CIs!
2. **`NoduleMNIST3D B2` (`1,158 / 165 / 310`, `64³`, `300 × B32` Matched Stream `18208e38…`, `mean_864` Single-Exit `Fixed L16`)**:
   - **Vote 4**: Evaluate `Official_S0` (`91.32%`) vs `H_6x2`, `F_6x2`, `H_4x3` (and `G16`), saving per-case test logits, val selection step, Test AUROC, AUPRC, and Balanced ACC!

### Deliverables & Mandatory Co-Diagnosis Checkpoint After Stage B3
- Sync `outputs/engineer/com-loop/{stage_a_folding_audit.json, stage_b_train_telemetry.json, CTRATE_COM_LOOP_BENCHMARK.json, NODULE_COM_LOOP_BENCHMARK.json}` and write summary to `.aris/workbench/outputs/engineer/COM_LOOP_PHASE1_RESULTS.md`, then report via `superaris report --id com-loop-phase1-engineer --outcome completed`.
- **`main + writer + engineer` Gate Before Stage C (`Lung` + `Hepatic` + `KiTS23 150ep`)**:
  - `main` and `writer` immediately inspect all 4 votes, per-25-step loss curves, `H_6x2 vs F_6x2 vs H_4x3`, and per-disease `CT-RATE` deltas:
    - If clean GO (`CT-RATE` retrieval preserved/improved + wins emerging on `LP18 / ZS18 / Nodule`), immediately launch **Stage C (`Task06_Lung` `1,000` steps + `Task08_HepaticVessel` `1,000` steps + `KiTS23 150ep` matched `S0-match`)** on `GPU 1`!
    - If ANY metric shows unexpected degradation, `main` immediately convenes `writer` + `engineer` (with targeted web literature verification) to diagnose the exact root cause before launching Stage C.
