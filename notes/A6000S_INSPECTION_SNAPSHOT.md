# A6000s Read-Only Inspection Snapshot (Collected by `main` for `engineer`)

> Captured on 2026-12-08 (remote clock `Wed Dec 9 03:24:51 2026`) via read-only `ssh A6000s` because `engineer`'s Codex session has restricted network sandbox (`Operation not permitted` on port 22). `engineer` should audit and synthesize this verified raw evidence into `outputs/engineer/BASELINE_STATUS.md`.

---

## 1. Hardware, GPU Occupancy & Disk Space (`A6000s`)

- **Driver / CUDA**: NVIDIA-SMI 580.126.20, CUDA 13.0, PyTorch `2.10.0+cu128` in `/home/root123/ddw/primus-baseline/.conda/envs/primus/bin/python`.
- **GPU 0**: `NVIDIA RTX PRO 6000 Blackwell Server Edition` — `62,474 / 97,887 MiB` used (~`35.4 GiB` free), `0%` util, 36°C, 86W/600W.
  - Processes: PID `2013411` `VLLM::EngineCore` (`62,322 MiB`), PID `1122285` `Xorg` (`4 MiB`).
- **GPU 1**: `NVIDIA RTX PRO 6000 Blackwell Server Edition` — `80,342 / 97,887 MiB` used (~`17.5 GiB` free), `100%` util, 86°C, 494W/600W.
  - Processes: PID `1958680` `.../CAD-LoRA/envs/iuf/bin/python` (`80,320 MiB`), PID `1122285` `Xorg` (`4 MiB`).
- **Disk Space**:
  - `/` (`/dev/nvme0n1p2`, 1.8T): `1.6T` used, **only `55G` free (97% used)** — CRITICAL: never write large checkpoints or datasets under `/` or `/home`!
  - `/data2` (`/dev/sdb1`, 15T HDD, ~200 MB/s write): `13T` used, **`1.6T` free (89% used)**.

---

## 2. Data & Pretrained Weights Inventory (`/data2/primus-baseline`)

- **Only dataset present**: `Dataset220_KiTS2023` (489 CT cases; fold 0 split seed `12345` = **391 train / 98 val**).
  - Preprocessed fold-0 train-only CT normalization data: `/home/root123/ddw/primus-baseline/experiments/fold0-data/Dataset220_KiTS2023/COLIPRIPlans_3d_fullres` (`21.4 GiB`, 1 mm isotropic, 489 cases, verified pixel-exact).
  - Original 489-case preprocessed data: `/data2/primus-baseline/nnUNet_preprocessed` & `/data2/primus-baseline/nnUNet_raw`.
- **Pretrained weights**: `/data2/primus-baseline/weights/model.safetensors` (official Microsoft `COLIPRI-CRM`, key prefix `image_encoder.backbone.`).
- **Existing trained checkpoints**:
  - Frozen 3-seed baseline (train-only norm, seeds `17`, `29`, `43`): `/home/root123/ddw/primus-baseline/experiments/train-stats/baseline-s{17,29,43}/nnUNet_results/.../fold_0/checkpoint_final.safetensors` (note: seed 17 is the designated single-model representative).
  - Prior loop experiment outputs: `/data2/primus-baseline/loop/baseline-s17/nnUNet_results/Dataset220_KiTS2023/` containing:
    - `COLIPRIPilotBaseline__COLIPRIPlans__3d_fullres` (15ep baseline)
    - `COLIPRILoopPilotTrainer__COLIPRIPlans__3d_fullres` (15ep tail loop)
    - `COLIPRILoopTrainer__COLIPRIPlans__3d_fullres` (150ep tail loop)
    - `COLIPRIUntiedTrainer__COLIPRIPlans__3d_fullres` (150ep tail matched-init untied)
    - `COLIPRIShallowTrainer__COLIPRIPlans__3d_fullres` (stopped at ep 109)
    - `COLIPRIMiddlePilotTrainer__COLIPRIPlans__3d_fullres` (15ep middle loop)
    - `COLIPRIMiddleUntiedPilotTrainer__COLIPRIPlans__3d_fullres` (15ep middle untied)
  - Note: **No `COLIPRIHalf*` training run has been executed yet** (`half-queue.log` and `half-kv.log` are empty).

---

## 3. Architecture, Parameter Breakdown & Compute Cost (`PrimusV1-M`)

From `README.md`, `experiments/model_cost.md`, `trainers/colipri_trainer.py`, and `experiments/loop-audit/training_cost.json`:
- **Total parameters**: `145,291,131` (`144,085,536` transferred from COLIPRI backbone; `1,205,595` randomly initialized in `up_projection` segmentation decoder).
- **Input & Patching**: `160 × 160 × 160` 1-channel CT crop → `8³` stride-8 patch conv (`1 → 864`, `443,232` params) → **`20 × 20 × 20 = 8,000` tokens** (no CLS or register tokens).
- **Transformer Encoder (`network.eva.blocks`)**:
  - **16 EVA blocks** (`0..15`), each **`8,977,536` params** (`143,640,576` total = **98.86%** of whole network).
  - `D = 864`, `12` heads (`72` dim/head), SwiGLU MLP `H = 2,304`, **3D RoPE**, **no absolute positional embedding**, **LayerScale `0.1` (`gamma_1`, `gamma_2`)**, **DropPath `0.2`** (linearly scaled by depth), post-attention normalization, final encoder LayerNorm (`1,728` params).
- **Decoder (`up_projection` / `PatchDecode`)**:
  - Pure 3-stage transposed convolution (`2³` kernel/stride): `20³→40³ (864→168, 1,161,720 params)`, `40³→80³ (168→32, 43,104 params)`, `80³→160³ (32→3, 771 params)`.
  - **Crucial architectural property**: **NO multi-scale skip connections** from intermediate encoder layers; decoder reads ONLY the final encoder output!
  - Outputs 3 nested regions: `kidney + masses`, `masses`, `tumor`. Loss = Region Dice + BCE, deep supervision OFF.
- **FLOPs / MACs (`160³` crop)**:
  - Single forward crop: `2.9321 TMAC` (`5.8641 TFLOP`).
  - Per EVA block: `182.26 GMAC`, of which `QK^T + AV` (`2 N^2 D` with `N=8,000`) = `110.59 GMAC` (**60.35% of the entire network's MACs are full-sequence 8,000-token self-attention!**).
  - Training step (batch 2, math SDPA): `35.1706 TFLOP` (`11.728` fwd + `23.442` bwd); FlashAttention formula `38.710 TFLOP`.
- **Training & Inference Recipe**:
  - Optimizer: AdamW, `betas=(0.9, 0.98)`, `wd=0.05`, grad clip `1.0`, `torch.compile`, CUDA AMP.
  - Schedule: `150` pseudoepochs × `250` steps = `37,500` steps (global batch `2`, `75,000` crops). First `15` epochs linear warmup to peak LR `1e-4`, then polynomial decay.
  - Full 98-case validation: sliding window `160³`, step `0.5`, Gaussian overlap blending, 8-view mirroring (`3` axes) = **`9,949` windows × `8` views = `79,592` forward passes** (per-case windows range from `16` to `612`, median `80`).
- **Measured Single-GPU Runtime & VRAM (1 × RTX PRO 6000 Blackwell)**:
  - Single-GPU training throughput: `8.13–8.44` patch/s (full run incl. online val & checkpointing); peak VRAM **`13,538 MiB` (13.8% of 96 GiB)**; GPU util `98%`.
  - Full 150ep run: `~2.5 h` train (`8,886–9,225 s`) + `~47 min` 98-case val (`2,803–2,892 s`, `3.44–3.55` win/s, VRAM `7.47 GiB`) = **`~3.25–3.36` GPU-hours**.
  - **15-epoch matched Pilot (`3,750` steps)**: `~17–19 min` train (`1,045–1,133 s`) + `~47 min` 98-case val (`2,812–2,906 s`) = **`~1.08–1.12` hours** (fits well under the ≤2h single-run Pilot budget!).
  - **4-stream mirror validation** (micro-benchmarked on 2 full cases): `+14.3%–16.7%` faster with bit-identical logits/masks vs serial 8-view (batch-8 mirroring flips 4–10 voxels so was rejected for official eval).
  - Running 2 jobs on 1 GPU reduced total throughput by `-15.14%` (`19.96 → 16.94` patch/s across 2 GPUs), so 1 job per GPU is preferred.

---

## 4. Frozen Baseline Performance & Verified Error Analysis (`RESEARCH.md`, `BASELINE_ERRORS.md`)

- **Frozen 3-seed baseline (train-only 391-case norm, 150ep, 98 val cases)**:
  | Seed | Mean FG Dice | Kidney+Masses | Masses | Tumor | Mean Surface Dice (NSD) |
  |---|---:|---:|---:|---:|---:|
  | 17 (rep) | 87.41% | 97.01% | 84.23% | 81.00% | 80.59% |
  | 29 | 87.81% | 97.03% | 84.21% | 82.20% | 80.99% |
  | 43 | 87.65% | 96.59% | 84.15% | 82.20% | 80.94% |
  | **Mean ± Std** | **87.62% ± 0.20** | **96.88% ± 0.25** | **84.20% ± 0.04** | **81.80% ± 0.69** | **80.84%** |
  - Paper reference (COLIPRI v3 Table D.3): `85.77%`; local floor: `84.77%`.
  - Train-only norm vs 489-case norm (seed 17): `+0.366 pp` (`87.414%` vs `87.048%`, 95% CI `[−0.528, +1.274]`).
- **Verified Failure Modes**:
  1. **Tumor ↔ Renal Parenchyma boundary confusion**: Accounts for **62%–66%** of the entire Tumor Dice gap across all 3 seeds! ~90% of this confusion lies within 5 mm of the reference boundary, and **76.7%–77.9%** of the mid-band (`1.15–5 mm`) tumor miss comes from tumor components that are ALREADY partially overlapped by the prediction!
  2. **Small tumors (`≤4 cm`, 60/98 cases)**: Much harder (`~78.1%` Tumor Dice vs `~94.6%` for `>7 cm` 13 cases); persistent zero-overlap misses (`case_00180` and `case_00424` missed by all 3 seeds).
  3. **Tumor ↔ Cyst semantic confusion on large heterogeneous lesions**: e.g., `case_00417` (9.3 cm) achieves ~94.5% Masses Dice on all 3 seeds, yet Tumor Dice fluctuates wildly (`85.40% / 74.61% / 62.85%`) because tumor voxels are misclassified as cyst! Also cyst-positive 50 cases have only ~`53.3%` Cyst Dice, while negative cases suffer small false-positive cyst voxels.
  4. **Rule-based post-processing fails**: Largest tumor CC (`-0.27` to `-0.98 pp`), mass-majority removal (`-9.79 pp`), and KiTS23 2nd-place cyst→tumor relabel fallback (`0 pp`, adds pure FP) all fail.

---

## 5. Prior Loop Transformer Experiments Already Run on `A6000s` (CRITICAL Pitfalls & Findings)

1. **H1 Tail Loop (`trainers/loop_trainer.py`: blocks `0..11 + [12, 15]×2`, `127.34M` = `-12.36%` params, same `35.17 TFLOP`)**:
   - **15ep Pilot (seed 17)**: Shared `64.60%` vs Baseline `63.95%` (`+0.647 pp`), Tumor `+7.327 pp` (`52.69%` vs `45.36%`), mid-band miss `-10.228 pp` → passed pilot gate.
   - **150ep Full Run (seed 17)**: **REVERSED!**
     - Frozen baseline `87.414%` (Tumor `80.995%`, NSD `80.591%`, Cyst+ `53.26%`)
     - Shared Tail `87.170%` (`-0.245 pp`, Tumor `80.822%`, NSD `80.539%`, Cyst+ `50.39%`)
     - Matched-Init Untied `87.564%` (`+0.394 pp` over shared, Tumor `81.907%`, NSD `80.834%`)
   - **Catastrophic failure mode**: On `case_00417`, Shared Tail collapsed Tumor Dice from `85.40%` → **`10.18%`** (classifying `62,248/69,056` tumor voxels as cyst!). Even excluding `case_00417`, Shared still lagged Untied by `-0.327 pp` on Tumor Dice!
   - **Untied weight divergence**: Identically initialized untied tail copies diverged by **`34.41%` and `40.62%` Frobenius norm** by epoch 150 → proving late layers strongly specialize in non-shared roles!
   - **Mid-pass readout probe (pass 14 vs 16)**: Shared 2nd pass gave smaller Tumor Dice gain (`+0.479 pp`) than Baseline (`+0.604 pp`) and Untied (`+1.901 pp`), and worsened boundary miss (`+0.158 pp`).
   - **H1 Stopped** on 2026-12-03 (`9.81 GPU-h` spent; s29 stopped at ep 90, shallow s17 stopped at ep 109).
2. **Relaxed-Init SVD-LoRA (`experiments/relaxed-init/`, Bae et al. ICLR 2025 Average + rank-16 on tail 12..15)**:
   - Evaluated on 3 fixed 160³ crops (pre-finetune feature L2 vs 16-layer teacher):
     - Stepwise H1 `(12,15,12,15)`: **`0.17175`**
     - Pairwise Average `r=0`: `0.21804`
     - Pairwise Average + rank-16 SVD `r=16`: `0.20277` (only recovered `16.13%` of weight residual energy; worse than H1 on 3/3 cases → **`retain: false`**!).
3. **H2 Gated Extra Tail (`trainers/gated_loop_trainer.py`, 18 passes = 16 + zero-gated `[14, 15]`, `+12.43%` FLOPs)**:
   - CPU/4-crop audit passed (`alpha=0` exact identity; `alpha=0.1` probe reduced boundary miss `-0.240 pp`), never trained because H1 entered full training first.
4. **Middle Loop (`trainers/middle_trainer.py`: `0..5 + [6, 9]×2 + 10..15`, `127.34M` = `-12.36%` params)**:
   - Pre-finetune init screening (4 crops): `(6, 9, 6, 9)` = `0.17269` beat `(8, 9, 8, 9)` = `0.17774` and `(6, 7, 6, 7)` = `0.18097`.
   - **15ep Pilot (seed 17) COMPLETED (`experiments/loop-middle-pilot.json`, decision=`full`)**:
     - Shared Middle: **`66.040%`** (Kidney `92.20%`, Masses `53.69%`, Tumor `52.23%`)
     - vs 15ep Baseline (`63.952%`): **`+2.088 pp`** (Tumor **`+6.877 pp`**, 95% CI `[+2.11, +11.92]`)
     - vs 15ep Middle Untied (`58.771%`): **`+7.269 pp`** (95% CI `[+3.83, +10.88]` — huge early-warmup win over untied!)
     - vs Archived Tail Pilot (`64.599%`): `+1.441 pp` (Kidney `+2.90 pp`, preserved early/late specialization!)
   - **Status**: Full 150ep run NOT started yet (shifted to Half-Param exploration).
5. **Half-Param Middle Loop (`trainers/half_trainer.py`: `0..1 + [5, 9, 13]×4 + 14..15`, `64.49M` = `44.39%` params, same `35.17 TFLOP`)**:
   - Init screening: group-end `(5, 9, 13)` = `0.48500` beat `(2, 6, 10)` = `0.50137` and `(2, 7, 13)` = `0.55785` (notice much larger init gap `0.485` vs `0.173`!).
   - **Cross-loop K/V reuse probe (`experiments/loop-audit/half-kv-pretrained.json`)**: Reusing pass-1 K/V across passes 2–4 saves only `3.67%` FLOPs (`0.215 TFLOP/crop`, costs `79.1 MiB` FP16 cache) while causing **severe V drift** across passes (V relative L2 up to **`0.80–1.01`**, cosine dropping to **`0.55–0.68`**!) — falsifying naive K/V reuse.
   - **Status**: No training run started yet.

---

## 6. Key Engineering Pitfalls & Constraints Summary
1. **15-epoch warmup pilot can give false positives**: H1 Tail was `+0.65 pp` at 15ep (warmup end) yet `-0.25 pp` at 150ep! Any new pilot protocol must account for warmup-vs-convergence discrepancy (e.g., short-horizon decay schedule / teacher-distilled convergence / mechanism-specific diagnostics, not blindly trusting warmup-only Dice).
2. **Root disk `/` is 97% full (`55G` free)**: All new experiments/checkpoints MUST write to `/data2/primus-baseline/...`; watch `PRIMUS_CHECKPOINT_SPOOL` carefully (each best checkpoint is `1.74 GB`).
3. **Current GPU contention on `A6000s`**: GPU 0 has `35.4 GiB` free (`vLLM` holds 62 GiB idle), GPU 1 is 100% busy (`80.3 GiB` used). Single-GPU Primus training needs `~13.5 GiB` VRAM, so GPU 0 could fit 1 job right now ONLY if `vLLM` stays idle, or wait for GPU availability before Stage 2.
4. **Hard sharing alone does NOT save FLOPs or latency**: Fixed 16-pass loop models (`Tail`, `Middle`, `Half`) keep identical `35.17 TFLOP/step`, identical `13.2–13.5 GiB` VRAM, and identical `~3.3 h` runtime! Real compute/latency wins require **dynamic/adaptive loop depth (window-level or token-level early exit)** or **fewer passes with accuracy recovery**!
5. **Exact checkpoint loading & DropPath pitfalls**: `load_pretrained_weights` strictly checks all `image_encoder.backbone.*` keys against `model.safetensors`; shallow controls must align DropPath schedules carefully (`shallow_prefix.py` found `0.19%–4.00%` drift when DropPath differed); batch-8 mirroring breaks bit-exact labels (`4–10` flipped voxels), whereas 4-stream mirroring is bit-exact (`+14–16%` faster).
6. **High-value untapped levers in the current repo**:
   - **Frozen 87.62% 3-seed teacher checkpoints already exist on disk**, yet NO experiment has used teacher distillation (logit/feature/trajectory distillation) to bridge the `0.17–0.49` pre-finetune loopification drift!
   - **Zero per-iteration conditioning** (`_Tail` reuses identical `norm1/norm2/gamma_1/gamma_2` across loop passes — no step-specific LayerNorm/AdaLN/LayerScale/input-injection!).
   - **Zero multi-pass / multi-depth decoding** (`up_projection` only reads the final pass).
   - **Zero adaptive compute across the 9,949 sliding windows** (where vast majority of 3D CT windows are pure background or clean kidney with zero tumor ambiguity, yet all 79,592 forwards run all 16 heavy `N=8,000` attention layers!).
