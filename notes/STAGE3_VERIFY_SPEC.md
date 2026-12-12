# Stage-3 Idea Verification Spec (`Elastic-Loop COLIPRI`)

> **Authorization**: User authorized 2026-12-10 04:36 PST (“进行梳理，给其它角色派任务吧，进行实验验证 idea work 不 work 吧”).
> **Canonical Blueprint**: [refine-logs/FINAL_PROPOSAL.md](../refine-logs/FINAL_PROPOSAL.md) (ARIS 9.00/10 READY + `writer` V5 4-fix audit merged) & [.aris/workbench/outputs/writer/IDEA_AUDIT_V5_COLIPRI_BENCHMARK.md](../.aris/workbench/outputs/writer/IDEA_AUDIT_V5_COLIPRI_BENCHMARK.md).
> **Server & Safety**: `A6000s` ONLY. Zero writes to `/` (redirect `TMPDIR`, `TORCHINDUCTOR_CACHE_DIR`, `HF_HOME` to `/data2/primus-baseline/loop-v2/`). Reuse `.conda/envs/primus/bin/python` (NO conda/pip installs). Never edit original baseline code. **One-Shot + Hard Wall-Clock Caps**.

---

## Mandatory 4-Point Pre-Run Checklist (All Loop Scripts)
1. `mix_order_reduction(s)=False` enabled inside `torch._inductor.config` for all compiled looped stages (root cause of Stage-2 `S1/S1c` `InductorError`).
2. `oversample_foreground_percent=0.33` verified for all KiTS23 supervised training.
3. Tier-0 background skip in E2 emits **3-channel Sigmoid empty background** (`[0.0, 0.0, 0.0]` prob or `[-8.0, -8.0, -8.0]` pre-Sigmoid logit), NEVER 4-channel Softmax; gate pooling = `0.5·max + 0.5·topk_mean(k=16)`, `τ_bg` calibrated at `≥ 99.5%` train foreground-window recall.
4. All heavy artifacts/caches strictly under `/data2/primus-baseline/loop-v2/`.

---

## Immediate Execution Assignments

### Track 1 — `engineer` (`w1:p2`, Codex): `M2A` (0-GPU Text Unlock) + `M1-A` (`R001`: `S1c` & `S1` Decisive Tiebreaker)

#### Step 1A: `M2A` / `R004` — Zero-Env-Change Official Tokenizer Unlock & Leakage-Free E0 (`≤ 15 min`, 0 GPU)
- Download/sync ONLY `< 2 MB` official tokenizer/config files from `microsoft/BiomedVLP-CXR-BERT-specialized` (`vocab.txt`, `tokenizer_config.json`, `config.json`) + `microsoft/colipri` metadata to `/data2/primus-baseline/loop-v2/colipri_official_assets/`.
- Implement a clean pure-Python WordPiece tokenizer + pure-PyTorch BERT+AttentionPooler forward over the existing 201 text keys in `/data2/primus-baseline/weights/model.safetensors` (ZERO changes to `.conda/envs/primus`).
- Score the already-cached 311 E0 validation crop embeddings (`/data2/primus-baseline/loop-v2/stage2/E0/`) for 4-class zero-shot Top-1, macro AUROC, Text→Image R@1/R@5, AND run leakage-free clinical linear probe strictly on the **98 held-out validation patients**.
- Deliverable: `outputs/engineer/STAGE2_E0_TEXT_UNLOCKED.md` + `.json`.

#### Step 1B: `M1-A` / `R001` — Deploy `STAGE2_INDUCTOR_FIX.patch` & Run Decisive `S1c` (Primary Cyclic) + `S1` (Staged Control) (`≤ 55 min` per arm)
- **GPU Safety Rule**: Check `nvidia-smi` on `A6000s` before launching.
  - Only launch on a GPU with **`≥ 45 GiB` free VRAM** (currently GPU 1 has `~60.9 GiB` free while GPU 0 has `~14 GiB` free — **NEVER touch GPU 0 while `< 45 GiB` free**).
  - If only 1 GPU has `≥ 45 GiB` free, run **`S1c` FIRST** (primary Cyclic candidate that decides GO vs Pivot-12B!), then **`S1`** sequentially; if both GPUs free up, run `S1c ‖ S1` in parallel.
  - Note: If SSH is blocked inside Codex sandbox, write a clear `BLOCKED_SSH` report immediately so `main` can execute the exact verified SSH command on `engineer`'s behalf!
- **Protocol**: Exact E1 matched budget (`3,750` updates, `B=4`, `15,000` crops, `4,950` forced fg, seed 17, `fast_1view` 98-case eval) using `STAGE2_INDUCTOR_FIX.patch` + `e1_retry_inductor.py`.
- Deliverable: `outputs/engineer/STAGE3_R001_RESULTS.md` + `STAGE3_S1c.json` + `STAGE3_S1.json`.

#### Pre-Registered `R001` Decision Gate (vs completed `S2a = 67.68% FG / 52.00% Tumor`, `S0 = 75.71% / 63.68%`)
- **🟢 GO (8-block Cyclic confirmed)**: `S1c (L16) ≥ 70.68%` Mean FG (`S2a + 3.0 pp`) AND `≥ 54.00%` Tumor (`S2a + 2.0 pp`) → immediately proceed to **E2 (`R003`, 3-Tier vs 2-Tier Pre-Coda Gate)**, then **`M2B` (`CT-RATE valid_fixed`) & `M2C` (`MSD Task06_Lung + Task08_HVS`)**.
- **🟡 PIVOT (`Pivot-12B`)**: `S1c` within `S2a ± 1.5 pp` → immediately launch **`R002`: `Pivot-12B` (`Prelude[0..4] + Core[6,9]^r + Coda[11..15]`, `109.4M`, `-24.7%`) ‖ `S2a-12` (equally-aligned 12-block shallow control)**.
- **Simplicity Check**: If `S1c ≥ S1 - 0.5 pp`, confirm deletion of Staged/PhaseODE narrative permanently.

---

### Track 2 — `writer` (`w1:p3`, Gemini 4 Carbon High): Parallel `M1-B / M2B` Execution Prep (0 GPU)
- Deliverable (strictly inside `writer` packet scope): `.aris/workbench/outputs/writer/STAGE3_EXECUTION_PREP.md`.
- Tasks (so zero time is wasted once `R001` returns):
  1. Draft the exact **E2 (`R003`) & `Pivot-12B` (`R002`) implementation checklist** (exact layer indices, 3-channel Tier-0 blender value, `0.5·max + 0.5·topk(16)` gate math, `δ_ema` 100-step warmup, 2-tier vs 3-tier timing protocol).
  2. Draft the exact **`CT-RATE valid_fixed` (`R005`) streaming & `COLIPRI` `2mm 192³` official preprocessing spec** + exact 18-class OSL prompt templates and Table 1 / Table 2 / Table 3 paper skeletons.
