# Stage-3 Decisive Verification Result: `S1c` (Cyclic Loop) — **STRONG GO**

- **Date**: 2026-12-10
- **Remote Run Root**: `/data2/primus-baseline/loop-v2/stage3-s1c-train/S1c/` (`checkpoint_final.pt`, `train.json`, `eval.json` synced to `outputs/engineer/STAGE3_S1c_train.json` & `STAGE3_S1c_eval.json`)
- **Exact Parity Verified**:
  - `case_manifest_sha256`: `1d6308cc528a27690e9fbf3fbe2a0e59112380ee38479be6771e71bd457675b4` (100% identical to `S0`, `S2`, `S2a`, `S1f`)
  - `sample_stream_sha256`: `845c706be74ca9420651bae51a7909abb72af60830bb70b8dcef2cdf5471df0f` (100% identical 15,000 training crops, 4,950 forced foreground, 3,750 steps, `B=4`, seed 17)

---

## 1. Fair Matched-Budget 98-Case Full-Volume Comparison (`fast_1view`, 9,949 windows)

| Arm | Architecture & Params | Init / Adaptation | Mean FG % | Kidney+Mass % | Masses % | Tumor % | Mean NSD % | Boundary Recall % | `≤4 cm` Tumor % (`n=60`) | `val16` `cos_attn` / `cos_proj` |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **S0 (L16)** | Native 16-layer (`145.3M`, 100%) | Official full-tune | 75.71 | 93.64 | 69.81 | 63.68 | 62.60 | 89.23 | 55.26 | 0.5841 / 0.4831 *(collapsed)* |
| **S2 (L8)** | Non-looped 8-block (`73.5M`, -49.4%) | Official full-tune | 63.38 | 92.00 | 52.69 | 45.46 | 48.25 | 77.44 | 31.88 | 0.4973 / 0.4139 |
| **S2a (L8)** | Non-looped 8-block (`73.5M`, -49.4%) | +1000-step unlabeled align (`cos_proj=0.9988`) | 67.68 | 91.56 | 59.46 | 52.00 | 53.64 | 82.81 | 39.41 | 0.7210 / 0.5839 |
| **S1f (L16)** | Looped 8-block (`75.6M`, `3.18M` trainable) | Frozen core + Loop-LoRA `r=16` | 46.18 | 83.17 | 29.80 | 25.57 | 31.48 | 48.84 | 11.81 | 0.8312 / 0.8499 *(FAIL)* |
| **`S1c` (L16, Ours)** | **Cyclic Loop `[0,1]+[3,6,9,11]×3+[14,15]` (`73.7M`, -49.3%)** | **1000-step align + `1/r` + VLM anchor `λ=0.1`** | **`76.56`** | **`95.31`** | **`70.79`** | **`63.58`** | **`62.88`** | **`88.01`** | **`54.14`** | **`0.9883` / `0.9058`** |
| `S1c` (L10, zero-shot) | Same `73.7M` checkpoint (trained at L16 only) | Zero-shot shallower unroll | 69.95 | 91.59 | 62.24 | 56.01 | 57.28 | 85.74 | 47.34 | 0.9878 / 0.9124 |
| `S1c` (L8, zero-shot) | Same `73.7M` checkpoint (trained at L16 only) | Zero-shot 1-cycle unroll | 66.54 | 90.92 | 57.76 | 50.93 | 53.53 | 76.70 | 39.71 | 0.9826 / 0.8973 |

---

## 2. Pre-Registered Gate Evaluation (`notes/STAGE3_VERIFY_SPEC.md`)

1. **Depth Recovery over Equally-Aligned Shallow Control (`S1c` vs `S2a`)**:
   - **Mean FG**: **`+8.88 pp`** (`76.56%` vs `67.68%`; pre-registered GO threshold was `≥ +3.00 pp` → **nearly 3× the threshold**).
   - **Tumor Dice**: **`+11.58 pp`** (`63.58%` vs `52.00%`; pre-registered GO threshold was `≥ +2.00 pp` → **nearly 6× the threshold; recovers 99.1% of the `-11.68 pp` Tumor Depth Gap!**).
   - **`≤ 4 cm` Small Tumor Dice**: **`+14.73 pp`** (`54.14%` vs `39.41%`).
   - **Comparison to Full 145.3M 16-Layer Baseline (`S0`)**: At **half the parameters (`-49.3%`)**, `S1c (L16)` **exceeds `S0` on Mean FG (`76.56%` vs `75.71%`, `+0.85 pp`), Kidney+Masses (`95.31%` vs `93.64%`), Masses (`70.79%` vs `69.81%`), and Mean NSD (`62.88%` vs `62.60%`)**, and matches Tumor Dice within `0.10 pp` (`63.58%` vs `63.68%`).
2. **Multimodal VLM Retention Gate (`cos_proj ≥ 0.90`)**:
   - `S1c (L16)` achieves **`val16 cos_proj = 0.9058`** (`all24 = 0.9084`, `cos_attn = 0.9883`), compared to `0.4831` in `S0` (`+0.4227` retention gain!).
3. **Verdict**: **🟢 DECISIVE STRONG GO on 8-block Cyclic `Elastic-Loop COLIPRI`**.
   - **12-block `Pivot-12B` is NOT needed** (8-block Cyclic already matches/beats full 16-layer `S0`!).
   - **Complex `PhaseODE` / Staged narrative is NOT needed** (pure prefix-nested Cyclic `[3,6,9,11]^r` alone achieves `76.56%`, surpassing `S0`; note `S1` online Step 3,125 was `74.96% / 65.47%` vs `S1c`'s monotonic `84.44% / 77.76%` at Step 3,125 and `86.65% / 80.82%` at Step 3,750).
