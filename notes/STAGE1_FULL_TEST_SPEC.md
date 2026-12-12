# Stage-1 Complete Diagnostic Training Matrix (`Loop-COLIPRI`)

> **Authorization**: User explicitly approved (`2026-12-09`): use idle Blackwell GPUs on `A6000s` to run the complete comparative training test across ALL key arms, observe intermediate results after each stage/arm, and extract concrete signals to sharpen the final paper idea.
> **Environment & Safety**:
> - `A6000s` ONLY. Python: `/home/root123/ddw/primus-baseline/.conda/envs/primus/bin/python`.
> - Code: `/home/root123/ddw/primus-baseline/experiments/loop-v2/stage1/` (NEVER edit repo baseline files).
> - Heavy outputs/checkpoints: `/data2/primus-baseline/loop-v2/stage1/` (NEVER write to `/`).
> - Reuse `/dev/shm/loop_v2_kits23/` and `experiments/loop-v2/infra/` (`fast_val.py`, `blackwell_opt.py`).

---

## HARD ANTI-OVER-VERIFICATION RULES (MANDATORY)

1. **One-Shot Per Arm**: Each arm trains ONCE (`30` epochs, `seed=17`, `BF16 + FlashAttention + torch.compile(default)`) and validates ONCE via `fast_val.py --mode fast_1view` (all 98 KiTS23 val cases).
2. **FORBIDDEN**: NO `batched_8view` runs, NO FP16/cuDNN repeat runs, NO hyperparameter grid retries, NO 150-epoch runs in this round.
3. **Progressive Local Sync**: Immediately after **each arm** (and right after `Arm 1` Stage-1.1 unlabeled self-alignment) finishes, sync its JSON + update `/Users/moon/.gemini/antigravity/scratch/superaris-workspace/outputs/engineer/STAGE1_DIAGNOSTICS.md` so `main` and the user can inspect intermediate results live!

---

## Shared Apples-to-Apples Training Protocol (All 4 Arms)

- **Compute**: Check `nvidia-smi` once at launch. Prefer **2-GPU Sync DDP (`2×B=8`, Global `B=16`)** (`~11.9 min` train + `~4.2 min` val). If GPU 0 becomes busy, fall back cleanly to GPU 1 `B=8` × `grad_accum=2` to keep **EXACT Global `B=16`** across all arms!
- **Dataset**: `/dev/shm/loop_v2_kits23/` KiTS23 fold 0 (`391` train / `98` val, train-only CT stats).
- **Closed-Cycle Zero-KD 30-Epoch Schedule**:
  - `30` pseudo-epochs × `500` patches = `15,000` patches (`938` optimizer steps @ Global `B=16`).
  - `3` epochs linear warmup (`94` steps) + `27` epochs poly decay (`exponent=0.9`), peak `lr = 2.83e-4` (`sqrt(16/2) × 1e-4`), `AdamW(betas=(0.9, 0.98), weight_decay=0.05, fused=True)`, `grad_clip=1.0`.
  - Loss: Pure `Region Dice + BCE` (**ZERO downstream `s17` teacher KD!**).
  - Intermediate telemetry: Log train loss & online val Dice (`50` iters) at epochs `5, 10, 15, 20, 25, 30`.
- **Unified End-of-Arm Evaluation (All 98 Val Cases via `fast_1view`)**:
  - `Mean FG Dice`, `Kidney+Masses`, `Masses`, `Tumor`, `Mean NSD`;
  - Clinical error subgroups: `1.15–5mm` tumor boundary recall, `≤4 cm` Tumor Dice, `Cyst+` Dice, zero-overlap tumor components/cases, `case_00417 tumor→cyst %`;
  - Multimodal foundation probe: `COLIPRI` frozen `AttentionPool1D` `cos_attn` & `MeanProjector` `cos_proj` vs frozen original 16-layer `COLIPRI-CRM` on the 8 blind crops + 16 val crops;
  - Real wall-clock training time, 98-case val time, peak VRAM, and single-crop BF16 encoder latency (`ms` & speedup vs `Arm 0`).

---

## The 4 High-Signal Arms (Run in Order, Syncing After Each!)

### 1. `Arm 0` — Native 16-Layer Baseline (`145.3M`, `~16 min`)
- Official `COLIPRI-PrimusV1-M` (`blocks[0..15]`).
- Sync: `outputs/engineer/stage1_arm0.json` + update `STAGE1_DIAGNOSTICS.md`.

### 2. `Arm 2` — Non-Looped Shallow 8-Layer Control (`73.7M [-49.3%]`, `~10 min`)
- Exact SAME 8 intact `COLIPRI-CRM` blocks as `PhaseODE` (`[0, 1, 3, 6, 9, 11, 14, 15]`), run **WITHOUT looping** (`L=8` fixed, `1.90×` speed).
- **Why run second**: Fast (`~10 min`), immediately establishes the exact same-parameter non-looped floor so we see whether looping (`Arm 1`) beats plain layer dropping!
- Sync: `outputs/engineer/stage1_arm2_shallow8.json` + update `STAGE1_DIAGNOSTICS.md`.

### 3. `Arm 1` — `PhaseODE-COLIPRI` (`[3,6,9,11]`, `73.7M [-49.3%]`, Elastic `L8/L10/L16`, `~28 min`)
- **Stage 1.1 — Task-Agnostic Unlabeled `COLIPRI-CRM` Foundation Self-Alignment (`1,000` steps @ Global `B=16`, `~7–8 min`)**:
  - Uses ONLY the 391 **unlabeled** CT crops (ZERO segmentation masks/labels, ZERO `s17` teacher!), aligning `PhaseODE-COLIPRI` (`Prelude[0..1] → G1[3]^r1 → G2[6,9]^r2 → G3[11]^r3 → Coda[14..15]`, per-depth LN, 3 zero-init rank-32 inter-phase transport bridges `171K`, learnable per-step damping $\delta_{m,k}$ & anchor reinjection $\eta_m$) to the **frozen official 581-key `COLIPRI-CRM`** teacher!
  - Per step, sample depth `(r1,r2,r3)` uniformly from `{(1,1,1)[L8], (2,1,2)[L10], (4,2,4)[L16]}`.
  - Loss: `L_mid_mse` (normalized MSE at Phase 1→2 vs `T_5`, Phase 2→3 vs `T_9`, Phase 3→Coda vs `T_13`) + `(1 - cos_dense(Z_out, T_15))` + `(1 - cos_attn(pooler(Z_out), pooler(T_15)))`.
  - **CRITICAL INTERMEDIATE CHECKPOINT & LOG**: Log step `0, 250, 500, 750, 1000` on the 8 blind crops for **`L8`, `L10`, `L16`** (`rel L2`, `cos_attn`, `cos_proj`), save checkpoint to `/data2/primus-baseline/loop-v2/stage1/arm1_aligned.safetensors`, and **immediately sync `outputs/engineer/stage1_arm1_align.json` + update `STAGE1_DIAGNOSTICS.md`**!
- **Stage 1.2 — 30-Epoch Zero-KD Elastic KiTS23 Fine-Tune (`~16 min`)**:
  - Load `arm1_aligned.safetensors` + fresh `PatchDecode`.
  - Train 30 epochs pure `Region Dice + BCE` with multi-depth sampling per step (`60% L16 (4,2,4), 20% L10 (2,1,2), 20% L8 (1,1,1)`).
  - Evaluate the **SAME single checkpoint** via `fast_1view` on ALL 98 val cases at:
    - **`L16 (4,2,4)`** (full depth)
    - **`L10 (2,1,2)`** (`~1.41×` speed)
    - **`L8 (1,1,1)`** (`~1.90×` speed)
    - **`L18 (4,3,4)`** (zero-shot test-time depth extrapolation! Check if `1.15–5mm` boundary recall improves!)
  - **Window-Level Adaptive Depth Oracle/Entropy Diagnostic** (zero extra training!): Using `L8` vs `L16` window logits on the 98 val cases, compute a quick **Adaptive Exit Pareto Table** (if windows with `max_fg_prob(L8) < τ` exit at `L8`, report `% windows exited at L8`, effective encoder speedup, and 98-case `Mean FG / Tumor Dice` for `τ ∈ {0.01, 0.05, 0.10, 0.20}`!).
  - Sync: `outputs/engineer/stage1_arm1_phaseode.json` + update `STAGE1_DIAGNOSTICS.md`.

### 4. `Arm 3` — `AMR-Loop3D` with Learnable Lightweight Router (`64.6M [-55.6%]`, `~15 min`)
- `7` intact pretrained blocks (`Prelude[0..1] + Core[4,7,10]×4 + Coda[14..15]`), `r=1` dense + `r=2,3,4` symmetric `2,536×2,536` Augmented-K FlashAttention with lossless Haar residual lifting (`β` learnable, init `0.75`).
- **Key Upgrade over Stage-0 v3**: Add a lightweight learnable router `r_i = w_r^T LN(H_i) + b_r` (`Linear(864, 1)`, `865` params) combined with normalized Haar variance (`score_i = haar_z + r_i`), with a Straight-Through soft gate multiplying the fine residual update (`sigmoid(score_i)` centered around 1.0 so gradients flow cleanly into `w_r`!).
- Train 30 epochs pure `Region Dice + BCE` (exact same Global `B=16` schedule!).
- Evaluate via `fast_1view` on all 98 val cases + re-measure **trained router's 40-crop `K_fine=1,536` boundary / tumor / small-tumor recall** (seeing directly if `17.6%` jumps to `70–90%+` after learning!) + `cos_attn / cos_proj` + real 98-case wall-clock speedup vs `Arm 0`!
- Sync: `outputs/engineer/stage1_arm3_amr.json` + final `outputs/engineer/STAGE1_DIAGNOSTICS.md`.

---

## Completion Signal
- Write final consolidated summary + all intermediate curves & comparison tables to `/Users/moon/.gemini/antigravity/scratch/superaris-workspace/outputs/engineer/STAGE1_DIAGNOSTICS.md` and end reply with `STAGE1_FULL_DIAGNOSTICS_DONE`.
