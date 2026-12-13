# `CoM-Loop` Single-Card `4090s GPU 3` Zero-Bloat Strengthening Spec (`2026-12-12 19:50 PST`)

## 1. User Authorization & Hard Constraints
- **User Instruction**: *"4090空了，只占一张卡继续做实验吧"*
- **STRICT SINGLE-CARD RULE (`4090s GPU 3` ONLY)**:
  - Lock `CUDA_VISIBLE_DEVICES=GPU-d0550b2a-2978-fa35-2377-0286cd174eec` (physical `GPU 3` on `4090s`, `49,140 MiB` VRAM, verified `0% util, 15 MiB used, other_compute_pids == []`).
  - **NEVER** touch `GPU 0`, `GPU 1`, or `GPU 2` on `4090s`!
- **STRICT NON-INTERFERENCE WITH ACTIVE `A6000s` (`KiTS23`) & `3090` (`Hepatic`)**:
  - Do **NOT** edit any existing file in `experiments/loop-v2/com_loop_clean/`, `experiments/loop-v2/com_loop_stagec/`, or `experiments/loop-v2/com_loop_portable/`.
  - Do **NOT** `git pull` or launch any GPU process on `A6000s` or `3090` (`A6000s` may only be read via read-only `rsync`/`scp` of existing clean Stage-A/B artifacts).
  - Place all new code in `experiments/loop-v2/com_loop_4090_ext/`, commit & push to GitHub `origin/main` (`0` weights/large files in Git!), and `git pull --ff-only` **ONLY on `4090s:/data/ddw/medical`**.
  - Store all remote outputs on `4090s` under `/data/ddw/medical_data/loop-v2/com_loop_4090_ext/` (treat existing `com_loop_clean/` and `nnunet_stagec_clean/` as read-only inputs).
  - Sync lightweight JSON metrics continuously to local `outputs/engineer/com-loop-clean/4090s-ext/` and write the launch + Stage-E1 report to `.aris/workbench/outputs/engineer/COM_LOOP_4090_SINGLE_GPU_EXT.md`.

---

## 2. Ordered 2-Stage High-ROI Queue on `4090s GPU 3` ONLY

### Stage E1 (`≤ 35 min` total on `4090s GPU 3` — Direct Empirical Closure of Codex Round-4 Attribution Scope)
1. **`E1-A` (`~5 min`): Frozen-Core `F_6x2_clean` 3-Seed `{17, 29, 43}` `NoduleMNIST3D B2`**:
   - Copy `F_6x2_clean.pt` (`sha256: c0122805ab58b6c5dc7a04a5fcd7a79d0f1512a468c60af20b05c0ec3a742c83`) read-only from `A6000s:/data2/primus-baseline/loop-v2/com_loop_clean/F_6x2_clean.pt` to `4090s:/data/ddw/medical_data/loop-v2/com_loop_4090_ext/F_6x2_clean.pt` and verify SHA-256.
   - Evaluate `F_6x2_clean` under the exact same 3-seed `{17, 29, 43}` `300 × B32` `NoduleMNIST3D B2` protocol and deterministic streams as `clean_nodule.py`, computing seed-conditional `B=10,000` paired bootstrap CIs against the existing clean `Official_S0` and `H_6x2_clean` shards.
2. **`E1-B` (`~20–25 min`): End-to-End Memory-Free Stage-B Conversion (`H_6x2_NoMem_StageB_clean`) + 3-Seed `NoduleMNIST3D B2`**:
   - Copy the clean zero-overlap Stage-A `6x2-IndepOddEven` folded init and clean Stage-B1 cache (`c6f5aebc9845…`, `0` validation overlap across all 25 checks) read-only from `A6000s:/data2/primus-baseline/loop-v2/com_loop_clean/` over the internal `192.168.166.133 → 192.168.167.96` subnet to `4090s:/data/ddw/medical_data/loop-v2/com_loop_4090_ext/`.
   - Run 500 steps of Stage-B2 on `4090s GPU 3` with `Memory` disabled/omitted **from Step 0 throughout conversion** (`H_6x2_NoMem_StageB_clean.pt`, identical optimizer/LR schedule/seed/2,000-view order as `H_6x2_clean`, recording 24-patient holdout cosine at every evaluation step).
   - Evaluate `H_6x2_NoMem_StageB_clean.pt` (with `Memory` still absent downstream) on the exact same 3-seed `{17, 29, 43}` `NoduleMNIST3D B2` protocol, comparing head-to-head against `Official_S0`, `H_6x2_clean`, and downstream-deleted `H_6x2_clean_MemoryOFF`!
   - Write **`outputs/engineer/com-loop-clean/4090s-ext/STAGE_E1_CLEAN_ATTRIBUTION_CONTROLS.json`** immediately when Stage E1 finishes (`~20:25–20:30 PST`)!

### Stage E2 (Detached Background on `4090s GPU 3` ONLY — Same-Host `4090s` `Lung_S0_150ep` + Frozen-Core `Lung_F_6x2_clean_150ep`)
- Immediately after Stage E1 finishes on `4090s GPU 3`, auto-chain Stage E2 on **ONLY `4090s GPU 3`** (`UUID = GPU-d0550b2a-2978-fa35-2377-0286cd174eec`) reusing the already-staged clean `Dataset006_Lung` (`nnUNet_preprocessed/Dataset006_Lung/COLIPRIPlans.json`, exact `seed=17`, bit-matched `626d0033…` train stream & `d8cf2cce…` val stream):
  1. Benchmark `step20` throughput on `GPU 3`: if dual-concurrent `Lung_S0_150ep ‖ Lung_F_6x2_clean_150ep` on `GPU 3` (`mem_fraction = 0.44` each, `~24.5 / 49.1 GiB` VRAM) achieves aggregate `≥ 2.6 steps/s` (`≥ 1.3 steps/s` per worker), run both concurrently on `GPU 3`; otherwise run **`Lung_S0_150ep` FIRST** as a single worker (`~2.43 steps/s`) so **`LUNG_4090_SAMEHOST_S0_VS_H4X3_BENCHMARK.json`** seals as fast as possible, followed sequentially on `GPU 3` by **`Lung_F_6x2_clean_150ep`** (`LUNG_4090_SAMEHOST_F6X2_BENCHMARK.json`)!
  2. Ensure a detached background watcher/sync pulls `4090s-ext/*.json` locally alongside `watch_clean.py`.
  3. Once Stage E1 (`STAGE_E1_CLEAN_ATTRIBUTION_CONTROLS.json`) is complete & synced AND Stage E2 has passed `Lung_step20.json` on `4090s GPU 3`, write `.aris/workbench/outputs/engineer/COM_LOOP_4090_SINGLE_GPU_EXT.md` and run `superaris report` on `com-loop-4090-gpu3-ext-engineer` (`--outcome completed`) while Stage E2 continues detached on `4090s GPU 3`!
