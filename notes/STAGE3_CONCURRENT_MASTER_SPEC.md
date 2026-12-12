# Stage-3 Maximum-Concurrency Master Execution Spec (`Wave 0` ‖ `Datasets` ‖ `Wave 1` → `Wave 2` → `Wave 3`)

- **Authorization**: User authorized 2026-12-10 10:46 PST (“尽量并发合理安排实验，快速高效做完实验”).
- **Canonical Blueprint & Audit Rules**: [ADVERSARIAL_AUDIT_SYNTHESIS.md](ADVERSARIAL_AUDIT_SYNTHESIS.md), [FINAL_PROPOSAL.md](../refine-logs/FINAL_PROPOSAL.md), [.aris/workbench/outputs/writer/STAGE3_EXECUTION_PREP.md](../.aris/workbench/outputs/writer/STAGE3_EXECUTION_PREP.md), [.aris/workbench/outputs/engineer/ADVERSARIAL_AUDIT_R2.md](../.aris/workbench/outputs/engineer/ADVERSARIAL_AUDIT_R2.md).

---

## 0. Live Concurrent Jobs ALREADY Running on `A6000s` (DO NOT KILL OR COLLIDE!)

1. **`screen: stage3_wave0` (Live on GPU 1, holding `/data2/primus-baseline/loop-v2/locks/global_gpu1.lock` per arm)**:
   - Driver: `/data2/primus-baseline/loop-v2/stage3-gate1-controls/wave0_driver.py`
   - Running sequentially on `CUDA_VISIBLE_DEVICES=1`:
     - **`Arm A` (`S2a-L8 + 0.1·A`)**: `train` (3,750 steps, `3,750/3,750` teacher cache hits) → `eval` (98 cases `fast_1view`) [`~20 min`];
     - **`S0-L16 + 0.1·A`**: `train` (3,750 steps, `3,750/3,750` teacher cache hits) → `eval` (98 cases `fast_1view`) [`~37 min`].
   - Progress JSON: `/data2/primus-baseline/loop-v2/stage3-gate1-controls/wave0_status.json`.
   - **Rule**: NEVER kill `stage3_wave0`, NEVER overwrite `/data2/primus-baseline/loop-v2/stage3-gate1-controls/`, and NEVER edit `/home/root123/ddw/primus-baseline/experiments/loop-v2/stage2/*.py` (its SHA-256 is part of the `3,750/3,750` teacher cache key!).

2. **`screen: stage3_datasets` (Live on Network/CPU, `0` GPU)**:
   - Script: `/data2/primus-baseline/loop-v2/datasets/download_msd_datasets.sh` (`24`-stream `fast_range_dl.py` via `hf-mirror.com`).
   - Downloading & extracting into `/data2/primus-baseline/loop-v2/datasets/`:
     - **`Task06_Lung`** (`N=64` Thoracic Lung Cancer 3D CTs — COLIPRI Table D.3)
     - **`Task08_HepaticVessel`** (`N=303` Hepatic Vessel + Liver Tumor 3D CTs — COLIPRI Table D.3)
     - **`nodulemnist3d_64.npz`** (LUNA16 Thoracic 3D CT Nodules)
   - Automatically pauses whenever `/data2/primus-baseline/loop-v2/locks/PAUSE_IO` exists.

3. **GPU Allocation & Lock Discipline (`A6000s` ONLY)**:
   - **GPU 1**: Coordinate exclusively via `fcntl.flock` on `/data2/primus-baseline/loop-v2/locks/global_gpu1.lock` AND verify `memory.used < 2500 MiB` before starting a job.
   - **GPU 0 (Opportunistic 2-GPU Parallelism)**: Currently occupied by external lab processes (`~71 GiB` used). Before each queued job in `Wave 1` / `Wave 2`, check if GPU 0 has `memory.used < 2000 MiB` AND `utilization.gpu == 0%` across two checks 20s apart; if and only if GPU 0 has genuinely freed up, acquire `/data2/primus-baseline/loop-v2/locks/global_gpu0.lock` and run independent jobs (`Arm B` ‖ `E2-Clean`, or `Task06_Lung` arms) across **BOTH GPUs in parallel**! Otherwise, never touch GPU 0.
   - **Zero `/` Root Writes**: Redirect `TMPDIR`, `TORCHINDUCTOR_CACHE_DIR`, `TRITON_CACHE_DIR`, `HF_HOME` strictly under `/data2/primus-baseline/loop-v2/`. Never install packages or modify `.conda/envs/primus`.

---

## 1. Assignment for `engineer` (`w1:p2`, Handle `stage3-wave12-engineer`)

While `stage3_wave0` runs on GPU 1 (`~45 min` remaining), **immediately build and CPU-verify (`CUDA_VISIBLE_DEVICES=""`) the clean Stage-3 codebase** in `/home/root123/ddw/primus-baseline/experiments/loop-v2/stage3_clean/` (outputs in `/data2/primus-baseline/loop-v2/stage3-clean/`), launch a detached auto-chaining queue daemon (`screen -dmS stage3_wave12`), and report `STAGE3_WAVE12_READY_AND_LAUNCHED.md` as soon as CPU unit tests pass and `stage3_wave12` is live (waiting on `global_gpu1.lock` / opportunistic GPU 0 — OR after the first queued GPU phase starts).

### 1.1 Mandatory Architecture & Code Cleanliness Specification (`stage3_clean/`)

1. **`ElasticLoopClean` (100% Spec-Matched to `FINAL_PROPOSAL.md` — True Prefix-Nested Cyclic)**:
   - Retained pretrained blocks (`0`-based): `Prelude[0, 1]` (2 blocks), `Core[3, 6, 9, 11]` (4 shared blocks), `Coda[14, 15]` (2 blocks), single standard 3-channel Sigmoid `PatchDecode` (`1,205,595` params).
   - Execution depths: **`r ∈ {1 (L8), 2 (L12), 3 (L16)}`** (`[0,1] + [3,6,9,11]×r + [14,15]`).
   - **Zero legacy `PhaseODE` confounders**: **`β ≡ 1` everywhere, `0` `delta` damping, `0` `eta` phase-entry scalars, `0` bridges** (`use_cycle_bridges: bool = False` by default).
   - **Discrete per-visit `norm1` & `norm2` (`+27,648` net params, `0` extra LN kernels)**: Unshare `norm1` and `norm2` affine `(weight, bias)` across the `12` core visits (`step_idx = 4*(k-1) + j` for `k∈{1,2,3}, j∈{0..3}`, `41,472` total replacing `13,824` shared core LNs, initialized directly from pretrained layers `2..13`'s `norm1/norm2`).
   - **`PreCodaGate` (`1,730` params)**: Mounted on **`h_6`** (output of Cycle 1 `[3,6,9,11]`, **BEFORE `Coda[14,15]`**), taking `h_6.detach()` (or `step_norm(h_6.detach())` with zero learned params): `Linear(864 → 2)` + `0.5 * tok_logits.max(dim=1).values + 0.5 * tok_logits.topk(16, dim=1).values.mean(1)` → `[logit_fg, logit_hard]`.
   - Total trainable student parameters (`use_cycle_bridges=False`): **`73,500,221`** (`73,470,843 + 27,648 + 1,730`, `-49.41%` vs `S0`).
   - *(Pre-registered automated fallback flag `use_cycle_bridges=True`)*: Optional 3 rank-32 inter-cycle residual bridges (`LN(864) → Linear(864,32,bias=False) → Linear(32,864,bias=False)`, zero-init `up`, `+171,072` params) placed strictly at cycle boundaries `after visit 4 (included in h_6!), visit 8, visit 12` with `β ≡ 1` (preserving 100% bit-exact `h_6` tensor prefix!). **Run `use_cycle_bridges=True` ONLY if bridge-free `E2-Clean Fixed-L16` Mean FG `< 75.06%` (`76.56% - 1.50 pp`).**

2. **`PureCyclicFromS2a` (`Arm B` — Single-Variable Cyclic Control vs `Arm A`)**:
   - Load `/data2/primus-baseline/loop-v2/stage2/S2a/aligned.safetensors` (`73,470,843` total params w/ identical fresh `PatchDecode` seed 17 init as `S2a`), execute `Prelude[0,1] → Core[3,6,9,11]×3 (sharing S2a's native core norm1/norm2!) → Coda[14,15]` (`L16`), **`0` bridges, `0` `δ/η`, `0` `1/r` grad hook**, `λ = 0.1` VLM anchor. **`Arm B − Arm A` isolates pure `3×` cyclic recurrence with zero architectural or optimizer confounders!**

3. **Mandatory CPU & Oracle Unit Tests (`CUDA_VISIBLE_DEVICES=""`, must pass and record in `unit_tests.json` before GPU queue runs)**:
   - **Test 1 (Exact Prefix Equivalence)**: Verify in FP32 eval that `h_6` computed in `Fixed-L8`, `Fixed-L12`, `Fixed-L16`, and `3-Tier` has `max_abs_diff == 0.0`.
   - **Test 2 (`route-all-deep` & Compaction Equivalence)**: Verify that 3-Tier routing with `τ_bg = -inf, τ_deep = -inf` (and mixed batch compaction `idx_T0 / idx_T1 / idx_T2` with order restoration) matches `Fixed-L16` (`max_abs_diff < 1e-6`, exact RoPE batch slicing only when RoPE has batch dim, no double positional embedding, no premature `eva.norm` on `h_6`).
   - **Test 3 (Tier-0 3-Channel Logit + Gaussian Weight Blender Check)**: Verify Tier-0 skipped windows accumulate `[-8.0, -8.0, -8.0] * W_gauss` into the 3-channel logit buffer **AND accumulate `W_gauss` into the Gaussian weight denominator** (never `[0,0,0]` logits!). On 2 training cases once on GPU, verify Oracle `GT==0` window skip gives `|Δ Tumor Dice| < 0.03 pp`.
   - **Test 4 (Read-Through `3,750/3,750` Teacher Cache Verification)**: Verify read-through lookup against `/data2/primus-baseline/loop-v2/stage2/cache/e1_train_targets/27f4533e6b94bd1586d85c7a440a074296459c80435b831d0e0e600673a3fd15/` matches all `3,750` `(step, plan_rows)` keys and preserves the exact `seed 17 + step` RNG reset position after teacher lookup.
   - **Test 5 (`mix_order_reduction=False` + `oversample_foreground_percent=0.33`)**: Enforced across all compiled looped stages and KiTS23 training streams.

---

### 1.2 Auto-Chained `Wave 1` + `Wave 2` Queue (`screen: stage3_wave12`, Hard Per-Job Wall-Clock Caps)

Design `/data2/primus-baseline/loop-v2/stage3-clean/run_wave12_queue.py` (proper `.py` file, fresh subprocess per job so CUDA memory resets cleanly, writing live `/data2/primus-baseline/loop-v2/stage3-clean/queue_status.json`):

1. **`Job 1.1` — `Stage-I v2 Clean Unlabeled Alignment` (`cap: 2400s`, est. `~22 min`)**:
   - `1,000` steps, `B=4×4=16` (`16,000` unlabeled train crops, seed 17, AdamW `1e-4`, `wd=0.05`, BF16, `mix_order_reduction=False`).
   - Single-pass `r=3` prefix unroll per microbatch supervising **all 3 post-Coda exits** `k ∈ {1(L8), 2(L12), 3(L16)}` via `∑_{k=1}^3 [L_dense_cos(Coda(h_{2+4k}), T_15) + L_pool_cos(e_S^(k), e_T)] + 0.2 * L_token_mse(h_14, T_13)`.
   - Save `/data2/primus-baseline/loop-v2/stage3-clean/E2_Clean/aligned.safetensors` + `align.json` (recording `L8/L12/L16` `cos_attn` & `cos_proj`).

2. **`Job 1.2` — `Stage-II E2-Clean Shared-Prefix Joint Training` (`cap: 4200s`, est. `~40 min` w/ `3,750/3,750` cache hits)**:
   - Exact `845c706b...` 3,750-step KiTS23 fold-0 stream (`B=4`, `4,950` forced fg), read-through `3,750/3,750` teacher cache.
   - Single-pass shared `h_6` forward: `L_seg(L16) + 0.5 * L_seg(L8) + 0.2 * L_gate(h_6.detach()) + 0.1 * (1 - cos(e_S16, e_T))` (`δ_ema` 100-fg-step warmup), post-backward `p.grad.div_(3.0)` on shared core leaves once before `clip_grad_norm_(1.0)`. Also log per-interval pre-clip & post-scale core/decoder grad norms and clip trigger fraction!
   - Save `checkpoint_final.pt` + `train.json`.

3. **`Job 1.3` — `Arm B` (`PureCyclicFromS2a`, `cap: 4200s`, est. `~38 min` — runs IN PARALLEL on GPU 0 if GPU 0 is free, otherwise sequentially on GPU 1!)**:
   - `3,750` steps on exact `845c706b...` stream (`3,750/3,750` teacher cache hits) + 98-case `fast_1view` `L16` eval (`eval.json`).

4. **`Job 1.4` — `Exclusive Idle-GPU 98-Case Interleaved 3-Tier Speedup & Safety Benchmark` (`cap: 2700s`, est. `~22 min`)**:
   - Touch `/data2/primus-baseline/loop-v2/locks/PAUSE_IO` at start (always `unlink(missing_ok=True)` in `finally:`), verify exclusive idle GPU (`no external compute PIDs on this GPU`), calibrate `τ_bg` (`Recall(fg_win) ≥ 99.5%`, cap `≤ 0.15`) and `τ_deep` (`Q_0.35`, `Q_0.50`, `Q_0.65`) **strictly on 32 training volumes** (never on val!), verify 2-case Oracle empty-window skip `< 0.03 pp`, warm up all shapes, and run **interleaved** 98-case (`9,949`-window) timing & full clinical safety evaluation across:
     - `S0-L16` (same GPU, same session reference!)
     - `E2-Clean Fixed-L16` (and `Fixed-L12`, `Fixed-L8`)
     - `E2-Clean 2-Tier (Tier-0 bg-skip + L16)`
     - `E2-Clean 3-Tier Conservative (Q_0.35)`
     - `E2-Clean 3-Tier Balanced (Q_0.50)` *(+ `3-Tier Fast Q_0.65`)*
   - *(Automated Fallback Check)*: ONLY if `E2-Clean Fixed-L16` Mean FG `< 75.06%`, automatically run `E2_BridgedPrefix` (`use_cycle_bridges=True`, `β≡1` true `h_6` prefix) so Table 3 has `w/ vs w/o Cycle-Transition Bridges`.

5. **`Job 2.1` — `Multi-Checkpoint VLM Retention (311 KiTS23 Crops + Thoracic 2mm 192³ Lung CT OSL) & Clinical Probes` (`cap: 1800s`, est. `~10 min`)**:
   - Score ALL available checkpoints (`Official CRM`, `S0`, `S0+0.1A`, `S2`, `S2a`, `S2a+0.1A`, `Arm B`, `S1c`, `Stage-I v2 Clean L8/L12/L16`, `E2-Clean L8/L12/L16`) on:
     1. All **311 KiTS23 E0 validation crops** (`cos_attn`, `cos_proj`, 4-class zero-shot & R@1/R@5) + **98-patient leakage-free clinical probes** (`cyst`, `ccRCC`, `ISUP 3/4`);
     2. **Thoracic CT `2mm 192³` Native-Domain VLM Benchmark** on staged `Task06_Lung` (`N=64` full thoracic CTs, constructing paired lesion-containing vs tumor-free thoracic `2mm 192³` subvolumes via official `COLIPRI` `RAS+` → `2mm` linear → `[-1000,1000]→[-1,1]` → `192³` [`24³` dynamic 3D RoPE!], scoring pure-Python `BiomedVLP-CXR-BERT` OSL prompts `"Lung tumor." / "Lung nodule." / "Lung cancer."` vs `"No ..."` zero-shot AUROC/AUPRC + patient-split linear probe, plus `NoduleMNIST3D` if staged).

6. **`Job 2.2` — `COLIPRI Table D.3 Cross-Organ 3D Segmentation Transfer (`MSD Task06_Lung`, N=64)` (`cap: 4500s`, est. `~45 min`)**:
   - Wait for `/data2/primus-baseline/loop-v2/datasets/Task06_Lung/dataset.json` to exist.
   - Deterministic patient split (`seed 17`: `51` train / `13` val cases), standardized CT preprocessing + `160³` patch training (`1,500` updates, `B=4`, `33%` foreground oversampling, identical stream across arms): compare **`Official CRM (S0-Lung)`** vs **`Aligned Shallow (S2a-Lung, from KiTS23 Stage-I S2a)`** vs **`Elastic-Loop Clean (E2-Lung, transferred directly from KiTS23 `Stage-I v2 Clean` WITHOUT re-running unlabeled loop alignment — true Loop-Once, Transfer-Many!)`**, reporting full-volume Lung Cancer Dice, NSD, and 3-Tier sliding-window speedup! *(If time/GPU permits and `Task08_HepaticVessel` is extracted, optionally queue `Job 2.3` `Task08_HepaticVessel` 242/61 split under the same matched transfer recipe.)*

### 1.3 Sync & Reporting Protocol for `engineer`
- Once `stage3_clean/` passes all 5 CPU unit tests and `screen: stage3_wave12` is launched and active on `A6000s`, write `.aris/workbench/outputs/engineer/STAGE3_WAVE12_READY_AND_LAUNCHED.md` (documenting exact param counts, CPU equivalence diffs, cache key verification, and live queue PID/screen) and run:
  `/Users/moon/.local/share/uv/tools/superaris/bin/python -m superaris report /Users/moon/.gemini/antigravity/scratch/superaris-workspace --id stage3-wave12-engineer --outcome completed --message "stage3_clean verified on CPU and Wave-1+2 queue launched in screen stage3_wave12"`.
- Sync lightweight JSON results back to `outputs/engineer/` as waves complete.
