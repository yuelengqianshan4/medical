# A6000s 48-Hour Continuous Scaling & Zero-Retrain RRG Plan

## 1. User Mandate
"先给pro6000前把部分下好的数据集先写代码做测试，为之后的实验准备，让engineer派一个子agent去做。跑通，之后，也一直跑，先从小规模数据观察，增大步数一只让它跑两天。"

## 2. Strict Scientific & Safety Guardrails (Zero Leakage, Zero Interference)
- **STRICT ZERO LEAKAGE**: **NEVER** use `CT-RATE valid_fixed` (`ctrate_valid_fixed_3039`) volumes for calibration or Stage-B distillation! `CT-RATE valid_fixed` is **EVALUATION ONLY**. All unlabeled distillation/calibration uses ONLY the clean zero-overlap multi-organ training CT pool (`658` patients / `2,000`+ views on `/data2`, strictly disjoint from `CT-RATE`, `Nodule`, and Fold-0 val splits).
- **Hardware & Disk Guardrails**:
  - Run on `A6000s GPU 1` (`~92.5 GiB` free VRAM; keep peak VRAM `≤ 55 GiB` so other users' small `resad_env` process is never OOM'd). NEVER kill or disturb external processes, `download3039.py`, `3090`, or `4090s`.
  - Keep ALL files on `/data2/primus-baseline/...` (NEVER `/`). Save ONLY milestone checkpoints + lightweight JSON logs; delete intermediate temporary checkpoints if `/data2` free drops below `120 GiB`, and hard-stop writes if `/data2 < 80 GiB` or `/ < 20 GiB`.
  - Follow `AGENTS.md` `HERO-Anti-OverDefense`: build practical, clean code; no redundant hash theatre or defensive scaffolding.

## 3. Continuous Execution Pipeline (Total Continuous Wall Budget: ~48 Hours)

### Stage 0 — Prep & Small-Scale Smoke Tests (Subagent, ~30–60 min)
1. **`CT-RATE 3,039` Eval Script Smoke Test**: Implement & run on `16–32` already-downloaded `.nii.gz` scans + 3 CSVs from `/data2/primus-baseline/datasets/ctrate_valid_fixed_3039` (multi-reconstruction `_1/_2` + COLIPRI head-CT exclusion protocol), verifying alignment with RadGenome `_1` baseline.
2. **`nnFoundationViT (674M, 40L)` + `ReportGen-CT-RATE` + `Qwen3-VL-2B` Smoke Test**: Inspect 40-layer `Primus` weight keys, verify end-to-end report generation on `2–4` downloaded `CT-RATE` scans, log baseline metrics & VRAM/runtime to `outputs/engineer/com-loop-prep/prep_smoke.json`.

### Stage 1 — Small-Scale Observation Gate (~1–2 hours, Auto-Proceed if Healthy)
1. **`COLIPRI-CRM` (`H_6x2` vs `RRT_SVD`) Step-Scaling Pilot (`500 → 1,000 → 2,000` steps)**:
   - Resume/run from clean Stage-A weights on the zero-overlap unlabeled CT pool, evaluating `1,564`-vol `CT-RATE` (`ZS18`, `LP18`, `CT→R R@10`, `R→CT R@10`, `Lung Nodule ZS`) at steps **`500, 1000, 2000`** → sync to `outputs/engineer/com-loop-scale/colipri_scaling.json`.
2. **`nnFoundationViT (674M, 40L)` `CoM-Fold` vs `RRT_SVD` Small-Scale Pilot (`2 + 18×2 + 2 = 22` physical blocks, `~35%` param reduction)**:
   - Fold `40`-layer `nnFoundationViT` via `CoM-Fold` & equal-param `RRT_SVD`, run `500`-step unlabeled Stage-B pilot on zero-overlap CT, evaluate Step-0 + Step-500 teacher cosine AND **zero-retrain `ReportGen-CT-RATE`** (frozen adapter + frozen `Qwen3-VL-2B` LoRA!) on a fixed `32`-scan downloaded `CT-RATE` probe (`ROUGE-L / BLEU-4 / clinical finding keyword F1`) → sync to `outputs/engineer/com-loop-scale/nnf_rrg_pilot.json`.

### Stage 2 — Continuous 48-Hour Step-Scaling Campaign (Auto-Proceed After Healthy Stage 1)
Continue smoothly up to a **48-hour wall-clock budget**, logging & syncing JSON after EVERY milestone checkpoint:
1. **`COLIPRI-CRM` Extended Step-Scaling Curve**: Extend `H_6x2` and `RRT_SVD` through steps **`4,000 → 8,000`** (with `CT-RATE 1,564` eval at each milestone) — testing whether larger step budgets close the remaining `1.4–1.8 pp` retrieval gap to `145M Official_CRM` and mapping the full efficiency frontier vs `RRT_SVD`.
2. **`nnFoundationViT (674M, 40L)` Extended Step-Scaling & Zero-Retrain RRG Curve**: Extend `CoM-Fold` and `RRT_SVD` through steps **`1,500 → 3,000 → 6,000 → 10,000`** (bounded by the 48h clock), evaluating teacher cosine + frozen-head `ReportGen-CT-RATE` on `64–128` fixed downloaded `CT-RATE` scans at each milestone → sync to `outputs/engineer/com-loop-scale/nnf_rrg_scaling.json`.
3. **Opportunistic Priority Inserts (Between Checkpoints)**:
   - **As soon as `download3039.py` hits `3,039 / 3,039`**: run the ~20-min full `3,039`-volume `CT-RATE valid_fixed` zero-training evaluation (`Official_CRM / H_6x2 / H_4x3 / SharedLarge / RRT_SVD` + best scaled checkpoint) → `outputs/engineer/com-loop-clean/CTRATE_FULL3039_BENCHMARK.json`.
   - **If `A6000s GPU 0` or `GPU 1` becomes 100% exclusive (`other_compute_pids == []`)**: opportunistically run `P1-4 D0` formal 4-arm timing benchmark (~45 min) between scaling checkpoints!
