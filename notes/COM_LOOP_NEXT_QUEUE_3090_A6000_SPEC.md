# `CoM-Loop` Multi-Server Continuous Queue Plan (`2026-12-12 22:36 PST`)

> **User Mandate**: *"把下一个任务也提早排好，不是所有任务都是会有队列管理吗"* + *"4090空了，只占一张卡继续做实验吧"*
> **Core Safety Rules**:
> - **`4090s`**: STRICTLY `GPU 3` ONLY (`UUID = GPU-d0550b2a-2978-fa35-2377-0286cd174eec`). NEVER touch `GPUs 0, 1, 2`.
> - **`A6000s`**: STRICTLY `GPU 1` ONLY (`other_compute_pids == []`). Zero writes to `/`. Do NOT interrupt active `KiTS23_H_6x2_clean ‖ KiTS23_H_4x3_clean` (Ep 130+, ETA `~00:05 PST`).
> - **`3090`**: `GPUs 0 & 1` are BOTH 100% IDLE after sealing `HEPATIC_150EP_CLEAN_NATIVE_BENCHMARK.json`! All new outputs/caches MUST live on **`/mnt/data4T-2/ddw/medical_data/`** (`394 GB` free; NEVER write large files to `/mnt/data4T`). Cap `nnUNet_n_proc_DA` and keep `MALLOC_ARENA_MAX=2` so 2 concurrent workers stay safely within `62 GiB` host RAM.
> - **Non-interference**: Put all new queue scripts in `experiments/loop-v2/com_loop_next_queues/` (do NOT edit any active files in `com_loop_clean/`, `com_loop_stagec/`, `com_loop_portable/`, or `com_loop_4090_ext/`!).

---

## Pre-Queued Zero-Gap Pipelines Across All 3 Servers

### Queue 1 — `3090 GPUs 0 & 1` (LAUNCH IMMEDIATELY — Both Cards Currently 100% Idle!)
- **Goal**: Close the remaining blank Table-1 high-compression row (`H_4x3_clean` on `MSD Task08_HepaticVessel`) AND run a high-power (`N=61`, `4.7×` larger than `Lung`'s `N=13`) same-host `Signed Trajectory Readout` ablation (`H_6x2_clean_NoMem` on `MSD Task08_HepaticVessel`), directly comparable to our already-locked same-host `3090` `Hepatic_S0_150ep` (`67.8714%` Mean FG Dice / `70.3355%` 2mm NSD) and `Hepatic_H_6x2_clean_150ep` (`68.2641%` / `70.7533%`)!
- **Exact Assignment (1 Worker per Physical GPU for Maximum Speed & Zero Contention)**:
  - **`3090 GPU 0`**: `Hepatic_H_4x3_clean_150ep` (`86,209,083` params = `-40.66%`, `a320ca6fd6e5…`) → 61-case official 8-view native-grid validation → `outputs/engineer/com-loop-clean/3090-ext/HEPATIC_H4X3_150EP_CLEAN_NATIVE_BENCHMARK.json`.
  - **`3090 GPU 1`**: `Hepatic_H_6x2_clean_NoMem_150ep` (`97,791,867` params = `-32.69%`, `H_6x2_clean.pt` with downstream readout gate deleted, matching `Lung_H_6x2_clean_NoMem`) → 61-case official 8-view native-grid validation → `outputs/engineer/com-loop-clean/3090-ext/HEPATIC_NOMEM_150EP_CLEAN_NATIVE_BENCHMARK.json` (including paired `H_6x2_clean − H_6x2_clean_NoMem` `B=10,000` bootstrap on `61` cases!).
- **Strict Parity**: Reuse the exact `Dataset008_HepaticVessel` preprocessed folder, `COLIPRIPlans_3d_fullres`, `seed=17`, bit-exact train/val stream checks (`Hepatic_step1`, `Hepatic_step20`, `Hepatic_epoch15`) against `Hepatic_S0`, and detached local sync into `outputs/engineer/com-loop-clean/3090-ext/`.

### Queue 2 — `A6000s GPU 1` (AUTO-CHAIN IMMEDIATELY AFTER ACTIVE `KiTS23` WAVE-2 FINISHES, ZERO GAP!)
- **Watcher/Chainer**: Wait cleanly on the active `A6000s` `KiTS23` completion receipt (`KITS23_150EP_CLEAN_COM_LOOP_BENCHMARK.json` + `campaign_clean.json status == "complete"`) without touching the active process, then immediately run:
  1. **`A6000s-Post1` (`~4 min`)**: Full `1,564`-volume `CT-RATE` (`ZS18`, `ZS16`, `5×5 LP18`, `CT→Report R@10`, `Report→CT R@10`) evaluation of **`H_6x2_NoMem_StageB_clean.pt`** (`de91dcfa97158d8a874b96a30a2647320a0f581e6bb6a21f142e0e41b4eaac72`, copied read-only from `4090s` to `/data2/primus-baseline/loop-v2/com_loop_next/`) → `outputs/engineer/com-loop-clean/A6000s-ext/CTRATE_NOMEM_STAGEB_BENCHMARK.json` (completes the end-to-end Memory-free Stage-B proof on `CT-RATE` VLM too!).
  2. **`A6000s-Post2` (`~3.3 h`)**: Same-host **`KiTS23_H_6x2_clean_NoMem_150ep`** (`N=98` largest-cohort downstream readout ablation vs `KiTS23_H_6x2_clean_150ep` & `KiTS23_S0`) → `outputs/engineer/com-loop-clean/A6000s-ext/KITS23_NOMEM_150EP_CLEAN_BENCHMARK.json`.

### Queue 3 — `4090s GPU 3 ONLY` (ALREADY RUNNING STAGE E2; AUTO-CHAIN STAGE E3 AFTER STAGE E2 COMPLETES!)
- **Currently Active (`PID 2293683`)**: Stage E2 (`Lung_S0_150ep` + `Lung_F_6x2_clean_150ep` on `GPU 3` ONLY → `LUNG_4090_SAMEHOST_S0_VS_H4X3_BENCHMARK.json` & `LUNG_4090_SAMEHOST_F6X2_BENCHMARK.json`).
- **Pre-Queued Stage E3 (Auto-Chained Behind `e2.json status == "complete"`, STRICTLY `GPU 3` ONLY)**:
  - **Multi-seed `{29, 43}` `MSD Task06_Lung 150ep` paired `Official S0` vs `H_6x2_clean`** on `4090s GPU 3` ONLY (`LUNG_MULTISEED_S29_S43_CLEAN_BENCHMARK.json`), upgrading `MSD Task06_Lung` (`N=13`) to a **3-seed `{17, 29, 43}`** statistical benchmark!

---

## Immediate Deliverable for `engineer` (`w1:p2`)
1. Confirm `4090s GPU 3` Stage E2 passed `Lung_step20.json` / `after_step20.json`, write `.aris/workbench/outputs/engineer/COM_LOOP_4090_SINGLE_GPU_EXT.md`, and run `superaris report` on `com-loop-4090-gpu3-ext-engineer`.
2. Launch **Queue 1 (`3090 GPUs 0 & 1`)** past `Hepatic_step20.json`, arm the detached **Queue 2 (`A6000s GPU 1` post-`KiTS23` watcher)** and **Queue 3 (`4090s GPU 3` post-E2 Stage E3 watcher)**, verify all 3 servers' local JSON syncs, write `.aris/workbench/outputs/engineer/COM_LOOP_NEXT_QUEUES_LAUNCH.md`, and report on **`com-loop-next-queues-engineer`**.
