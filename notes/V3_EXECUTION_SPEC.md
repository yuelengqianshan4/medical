# Loop-COLIPRI V3 Execution Spec: Stage-0 v3 Fast Gate → Seamless Stage-1 DDP Pilot

> **Authorization**: User explicitly approved Option A (`2026-12-09`): run fast One-Shot Stage-0 v3 dual probes on GPU 1 (`≤ 5 min` total), and **automatically advance passing candidate(s) straight into 30-epoch fast Blackwell DDP Stage-1 training + 98-case `fast_1view` validation**!
> **Environment & Safety**:
> - `A6000s` ONLY. Python: `/home/root123/ddw/primus-baseline/.conda/envs/primus/bin/python`.
> - Code: `/home/root123/ddw/primus-baseline/experiments/loop-v2/v3/` (NEVER edit repo baseline files).
> - Heavy outputs/checkpoints/caches: `/data2/primus-baseline/loop-v2/v3/` and `/data2/primus-baseline/loop-v2/cache/` (NEVER write to `/`).
> - Reuse `/dev/shm/loop_v2_kits23/` RAM-staged dataset and `experiments/loop-v2/infra/` (`fast_val.py`, `blackwell_opt.py`, `data_stage.py`).

---

## HARD ANTI-OVER-VERIFICATION RULES (MANDATORY)

1. **One-Shot Execution ONLY**: Every probe, benchmark, and training arm runs **EXACTLY ONCE**.
2. **FORBIDDEN**:
   - NO repeat sweeps, NO alternate-precision re-runs (use `BF16 + FlashAttention + torch.compile(default)` ONLY!), NO chasing `0.01 pp` decimal noise, NO extra side-diagnostics not listed below.
   - NO `150-epoch` runs in this turn (30-epoch Pilot ONLY).
   - If a Stage-0 v3 probe fails its gate, record the exact measured numbers as **FAIL** immediately — DO NOT spend extra minutes trying to tune or retry it!
3. **Hard Time Budgets**:
   - **Step 1 (Stage-0 v3 Dual Gate)**: **Total runtime `≤ 5 min`** (script + GPU 1 execution + local sync of `STAGE0_V3_RESULTS.md`).
   - **Step 2 (Stage-1 Fast DDP Pilot)**: **`~16–20 min` per training arm** (`Arm 0` baseline + passing V3 arm(s)).

---

## Step 1: Stage-0 v3 Zero-Training Dual Gate (GPU 1, One-Shot, `≤ 5 min`)

Read full mathematical definitions in `/Users/moon/.gemini/antigravity/scratch/superaris-workspace/outputs/writer/PIVOT_PROPOSALS_V3.md`. Reuse existing frozen caches & 40-crop manifest from `/data2/primus-baseline/loop-v2/stage0/`.

### Probe 1A: `PhaseODE-COLIPRI` (`experiments/loop-v2/v3/stage0_phaseode.py`, target `≤ 60 s`)
- **Topology**: `8` intact pretrained `COLIPRI-CRM` blocks (`73.72M`, `-49.3%` params): `Prelude[0..1] → G1^r1 (Phase 1, 1 block a1∈{2..5}) → G2^r2 (Phase 2, 2 blocks (a2,b2)∈{(6,8),(6,9),(7,9)}) → G3^r3 (Phase 3, 1 block a3∈{10..13}) → Coda[14..15]`, using exact per-depth original `norm1/norm2` from `blocks[2..13]` at `L_eff=16` `(r1=4,r2=2,r3=4)` (and interpolated/subset norms at `L_eff=10` `(2,1,2)` and `L_eff=8` `(1,1,1)`).
- **4-Crop Anchor Selection** (`case_00000`–`00003` from `half-init.json`): Evaluate all `48` monotonic combinations under (i) unit stepping `β=1.0`, (ii) horizon-invariant damped stepping `τ_m / r_m`, and (iii) `Cycle` permutation `[a1, a2, b2, a3]×3` of the same 4 blocks. Lock the single best configuration on the 4 anchor crops.
- **8-Crop Independent Blind Evaluation**: Evaluate the locked configuration on the 8 independent stability crops at `L_eff = 16`, `L_eff = 10`, and `L_eff = 8`:
  - Dense `eva.norm` relative L2, native `COLIPRI AttentionPool1D` `cos_attn`, `MeanProjector` `cos_proj`;
  - Exact same-blocks `Cycle` comparison on the 8 blind crops;
  - BF16 B1 paired encoder steady-state speedup (`L_eff=8` and `L_eff=10` vs native 16-layer, `compile(default)`, ONE pass).
- **PASS Gate (on 8 blind crops)**:
  - `L_eff=16` `rel L2 < 0.340` AND beats same-blocks `Cycle` by `≥ 20%` AND `cos_attn ≥ 0.91` AND `L_eff=8` BF16 speedup `≥ 1.75×`.

### Probe 1B: `AMR-Loop3D` (`experiments/loop-v2/v3/stage0_amr.py`, target `≤ 90 s`)
- **Topology**: `7` intact pretrained `COLIPRI-CRM` blocks (`64.58M`, `-55.6%` params): `Prelude[0..1]` (2 dense) + `Core[4,7,10]` (`r=1` dense 3 blocks; `r=2,3,4` 9 symmetric **`2,536 × 2,536` Augmented-K FlashAttention** blocks) + `Coda[14..15]` (2 dense), with per-step original `norm1/norm2` from `blocks[2..13]` and lossless 3D Haar residual lifting (`1,000` `2×2×2` coarse macrocells + `K_fine=1,536` fine tokens).
- **One-Shot Scoring & Lifting Check** (on the 12 anchor+blind crops + exact 40 lesion crops from Stage-0B):
  - Score: `s_i = ZScore(||H_i - U_c||_2) + λ_sem * ZScore(log(a_i + eps))` where `a_i` is frozen `COLIPRI projector + AttentionPool1D` attention weight; test `λ_sem ∈ {0.0, 1.0}` and `β ∈ {0.75, 1.0}` (4 combos total, ~5s on GPU 1!).
  - Report: (i) 12-crop dense feature `rel L2`, `cos_attn`, `cos_proj`; (ii) 40-crop `K_fine=1,536` recall on `tumor_boundary (1.15–5mm)`, `≤4cm tumor`, `cyst`, `all_tumor` vs `GT Oracle-1536` (note coarse grid gives 100% full-depth coverage); (iii) BF16 B1 & B2 paired steady-state encoder speedup (`Augmented-K FlashAttention`, `compile(default)`, `0` graph breaks, ONE compile pass!).
- **PASS Gate**:
  - 12-crop `rel L2 < 0.350` AND `cos_attn ≥ 0.88` AND `GT Oracle-1536` boundary/small-tumor `≥ 99.0%` AND BF16 paired speedup `≥ 1.48×` (`0` graph breaks).

### Step 1 Deliverable & Immediate Branch Decision
- Sync immediately to local:
  - `/Users/moon/.gemini/antigravity/scratch/superaris-workspace/outputs/engineer/stage0_v3.json`
  - `/Users/moon/.gemini/antigravity/scratch/superaris-workspace/outputs/engineer/STAGE0_V3_RESULTS.md`
- **Branch**:
  - If **NEITHER** passes Step 1 → **STOP immediately** and reply `STAGE0_V3_BOTH_FAILED` (do NOT run Step 2).
  - If **≥1 passes** Step 1 → **Proceed immediately to Step 2 without waiting!**

---

## Step 2: Seamless Stage-1 Fast Blackwell DDP Pilot (ONLY for Passing V3 Candidate(s))

### Shared Fair Training & Eval Protocol (All Arms Identical!)
- **Compute**: Check live `nvidia-smi` once at launch. If both GPU 0 & GPU 1 have `≥ 55 GiB` free, run **2-GPU Sync DDP (`2×B=8`, Global `B=16`)** (`~16.4 min`/arm); if only GPU 1 is free, run **Single-GPU GPU 1 (`B=12`)** (`~27 min`/arm). **All arms MUST use the exact same Global `B` & step count!**
- **Dataset**: `/dev/shm/loop_v2_kits23/` KiTS23 fold 0 (`391` train / `98` val, train-only CT stats).
- **Schedule (Closed-Cycle Zero-KD 30-Epoch Pilot)**:
  - `30` pseudo-epochs × `500` patches = `15,000` patches (`938` steps @ Global `B=16`, `lr = 2.83e-4` [`sqrt(16/2)*1e-4`]; or `1,250` steps @ `B=12`, `lr = 2.45e-4`).
  - `3` epochs linear warmup + `27` epochs poly decay (`exponent=0.9`), AdamW (`betas=(0.9, 0.98)`, `wd=0.05`, `fused=True`), `grad_clip=1.0`, `BF16` + `FlashAttention` + `torch.compile(default)`, `Region Dice + BCE`, **ZERO downstream `s17` teacher KD**, `seed=17`, online val every 5 epochs (50 iters).
- **End-of-Run Evaluation (One-Shot)**:
  - Run `experiments/loop-v2/infra/fast_val.py --mode fast_1view` on ALL 98 KiTS23 validation cases (`~4.2 min`), reporting: `Mean FG Dice`, `Kidney+Masses`, `Masses`, `Tumor`, `Mean NSD`, `1.15–5mm boundary recall`, `≤4 cm Tumor Dice`, `zero-overlap tumor components/cases`, `case_00417 tumor→cyst %`.
  - Run `COLIPRI` multimodal embedding preservation probe (`cos_attn`, `cos_proj` vs frozen original 16-layer `COLIPRI-CRM` on the 12 anchor+blind crops & 20 val crops).
  - Record real training wall time, 98-case val wall time, peak VRAM, and real single-crop encoder latency (`ms` & speedup vs `Arm 0`).

### Arms to Execute
1. **`Arm 0` (Mandatory Matched Control)**: Native 16-layer `COLIPRI-PrimusV1-M` (`145.3M`) trained under the exact 30-epoch schedule above.
2. **Passing V3 Candidate Arm(s)** (strictly in order of Stage-0 v3 pass; if BOTH pass, run both!):
   - **If `PhaseODE-COLIPRI` passes**:
     - First run its **Task-Agnostic Unlabeled Foundation Self-Alignment** (`1,500` steps ≈ `8–10 min` on 391 **unlabeled** CT crops against frozen 581-key `COLIPRI-CRM`, zero KiTS labels, sampling `(r1,r2,r3) ∈ {(1,1,1), (2,2,2), (4,2,4)}`), logging post-alignment zero-shot `cos_attn / cos_proj` at `L_eff = 8, 12, 16`!
     - Then run the exact 30-epoch KiTS23 fine-tune (pure `Region Dice + BCE`, multi-depth random sampling `(r1,r2,r3) ∈ {(1,1,1), (2,2,2), (4,2,4)}` or `70% (4,2,4) + 15% (2,2,2) + 15% (1,1,1)` so all 3 elastic depths stay sharp!) and evaluate **`L_eff = 16`** AND **`L_eff = 8` fast mode** on 98-case `fast_1view`!
   - **If `AMR-Loop3D` passes**:
     - Run the exact 30-epoch KiTS23 fine-tune (`64.58M`, `7` dense + `9` symmetric `2536×2536` Augmented-K FlashAttention Haar-lifting blocks, pure `Region Dice + BCE`) and evaluate on 98-case `fast_1view` (plus verify real end-to-end 98-case val speedup vs `Arm 0`!).

### Final Deliverables
- Sync lightweight outputs back to local:
  - `/Users/moon/.gemini/antigravity/scratch/superaris-workspace/outputs/engineer/stage0_v3.json`
  - `/Users/moon/.gemini/antigravity/scratch/superaris-workspace/outputs/engineer/STAGE0_V3_RESULTS.md`
  - `/Users/moon/.gemini/antigravity/scratch/superaris-workspace/outputs/engineer/stage1_v3.json` (if Step 2 ran)
  - `/Users/moon/.gemini/antigravity/scratch/superaris-workspace/outputs/engineer/STAGE1_V3_RESULTS.md` (if Step 2 ran)
- End reply with `V3_PIPELINE_DONE` (or `STAGE0_V3_BOTH_FAILED` if neither passed Step 1).
