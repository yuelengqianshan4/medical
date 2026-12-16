# Distillation Scaling & Cross-Backbone Master Table (Live JSON-Driven)

- Generated UTC: `2026-12-16T02:27:55+00:00`
- Policy: CT-RATE 1,564 RadGenome and CT-RATE 3,039 valid_fixed are strictly separated in all tables and charts.
- Sources loaded: `189` JSON files

## Table 1A. COLIPRI 3D (144.09M -> 96.67M) — CT-RATE 1,564 RadGenome & NoduleMNIST3D (3-Seed)

| Model / Arm | Params (Delta) | Status | ZS18 (%) | ZS16 (%) | Nodule ZS (%) | LP18 (%) | CT->R R@10 (%) | R->CT R@10 (%) | Nod AUROC (%) | Nod AUPRC (%) | Nod Sens@80 (%) | Nod Sens@85 (%) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Official Teacher (S0) | 144.09M (0.00%) | sealed | 80.27 | 81.34 | 67.81 | 84.44 | 51.60 | 53.69 | 91.11 | 76.14 | 88.54 | 84.90 |
| CoM-Fold (H_6x2, 658 pts, 500 st) | 96.67M (-32.91%) | sealed | 80.21 | 81.13 | 66.32 | 84.10 | 49.74 | 52.29 | 91.28 | 77.48 | 89.06 | 85.42 |
| SharedLarge (658 pts, 500 st) | 96.66M (-32.91%) | sealed | 80.15 | 81.05 | 66.07 | 84.05 | 48.72 | 51.43 | 90.64 | 74.92 | 88.54 | 84.90 |
| NonLoop_Pruned11 (658 pts, 500 st) | 99.20M (-31.15%) | sealed | 79.85 | 80.39 | 63.74 | 83.43 | 44.37 | 46.91 | 91.25 | 75.72 | 88.54 | 83.85 |
| Iso-CoM (H1=H2=I, 500 st) | 96.67M (-32.91%) | sealed | 79.74 | 80.73 | 64.29 | 83.63 | 45.08 | 48.50 | 90.14 | 73.76 | 84.90 | 82.81 |
| RRT-SVD (ICLR'25, 500 st) | 96.67M (-32.91%) | sealed | 78.59 | 79.56 | 61.27 | 82.94 | 35.29 | 40.86 | 90.60 | 75.01 | 88.02 | 83.33 |
| CoM-Fold H_4x3 (500 st) | — (—) | sealed | 79.87 | 80.79 | 64.79 | 83.94 | 49.36 | 50.96 | 90.56 | 74.88 | 87.50 | 84.90 |
| CoM-Fold NoMem-StageB (500 st) | 96.67M (-32.91%) | sealed | 80.21 | 81.13 | 66.34 | 84.14 | 49.62 | 52.36 | 91.06 | 75.46 | 86.98 | 82.81 |
| SVD-LLM-3D (ICLR'25, P0-1c 500 st) | 96.67M (-32.91%) | complete | 80.62 | 81.55 | 67.31 | 84.37 | 50.77 | 53.16 | pending | pending | pending | pending |
| RRT-SVD tunedLR (P0-1c 500 st) | 96.67M (-32.91%) | complete | 79.13 | 79.99 | 62.02 | 83.02 | 37.21 | 43.72 | pending | pending | pending | pending |
| RRT-SVD tunedLR (P0-1c 2000 st) | 96.67M (-32.91%) | complete | 79.39 | 80.31 | 60.88 | 83.40 | 41.50 | 45.32 | pending | pending | pending | pending |
| NonLoop_Pruned11 fairLR (P0-1c 500 st) | 99.20M (-31.15%) | complete | 80.04 | 80.53 | 63.40 | 83.54 | 44.88 | 48.04 | pending | pending | pending | pending |
| CoM-Fold NoREPAIR (P0-1c 500 st) | 96.67M (-32.91%) | complete | 80.22 | 81.14 | 66.38 | 84.11 | 49.74 | 52.29 | pending | pending | pending | pending |
| CoM-Fold-Scale (Max-Balanced, 8000 st) | 96.67M (-32.91%) | complete | 80.57 | 81.37 | 66.28 | 84.37 | 50.58 | 52.62 | pending | pending | pending | pending |

## Table 1B. COLIPRI 3D — CT-RATE 3,039 Official `valid_fixed` (Strictly Separated Cohort)

| Cohort | Status | Progress |
| :--- | :--- | :--- |
| CT-RATE `valid_fixed` (3,039 volumes) | pending | download `202/3039` volumes (`complete`) |

## Table 1C. COLIPRI 3D — Native 150ep 8-View 3D Dense Segmentation

| Model / Arm | KiTS23 F0 Dice / NSD (%) | KiTS23 F1 Dice / NSD (%) | KiTS23 2-Fold Mean Dice / NSD (%) | MSD Lung 3-Seed Dice / NSD (%) | Hepatic F0 Dice / NSD (%) | Hepatic F1 Dice / NSD (%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Official Teacher (S0) | 87.41 / 80.59 | 86.90 / 78.21 | 87.16 / 79.40 | 74.17 / 77.26 | 67.87 / 70.34 | pending |
| CoM-Fold (H_6x2, 658 pts) | 86.92 / 80.10 | 85.72 / 76.73 | 86.32 / 78.41 | 72.23 / 75.20 | 68.26 / 70.75 | pending |
| SharedLarge (658 pts) | 86.81 / 79.81 | pending | pending | pending | pending | pending |
| RRT-SVD (658 pts) | 86.58 / 79.50 | pending | pending | pending | pending | pending |
| CoM-Fold-Scale (Max-Balanced, 8000 st) | pending | pending | pending | pending | pending | pending |

## Table 1D. P1-4 D0 Exclusive End-to-End Efficiency (`A6000s GPU 1`)

| Mode | Arm | Encoder Params | B1 p50 (ms) | B4 p50 (ms) | AdamW p50 (ms) | AdamW Peak (MiB) | Lung-13 E2E (s) | Lung Peak (MiB) | Lung-13 Dice (%) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| eager | S0 | 144.09M | 78.72 | 378.70 | 272.35 | 17472.7 | 465.74 | 2253.7 | 73.89 |
| eager | H6 | 96.67M | 88.99 | 441.24 | 309.03 | 20209.3 | 495.47 | 1818.3 | 74.59 |
| eager | H6_D0 | 96.67M | 79.50 | 378.89 | 271.01 | 16539.5 | 476.39 | 1806.2 | 74.60 |
| eager | NonLoop_Pruned11 | 99.20M | 54.51 | 269.42 | 191.61 | 12380.8 | 402.29 | 1788.9 | — |
| compile | S0 | 144.09M | 60.14 | 258.52 | 197.15 | 11369.2 | 445.65 | 1958.1 | 73.89 |
| compile | H6 | 96.67M | 68.58 | 291.71 | 213.19 | 11123.7 | 469.73 | 1803.3 | 74.59 |
| compile | H6_D0 | 96.67M | 60.36 | 256.45 | 197.85 | 11141.8 | 436.14 | 1803.3 | 74.59 |
| compile | NonLoop_Pruned11 | 99.20M | 41.17 | 182.92 | 137.69 | 7990.1 | 335.77 | 1786.9 | — |

## Table 2. nnFoundationViT 40L (551.36M -> 356.32M) — Frozen-LLM Radiology Report Generation

| Cohort | Model / Milestone | Params (Delta) | Status | Token Cos | Pooled Cos | ROUGE-L (%) | BLEU-4 (%) | Clinical F1 (%) |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| N=32 Pilot | Official Teacher (40L) | 551.36M (0.00%) | complete | — | — | 38.97 | 27.37 | 50.51 |
| N=32 Pilot | CoM-Fold (step 0) | 356.32M (-35.38%) | complete | 0.98772 | 0.99975 | 41.04 | 28.82 | 54.36 |
| N=32 Pilot | CoM-Fold (step 500) | 356.32M (-35.38%) | complete | 0.99222 | 0.99984 | 42.36 | 31.00 | 52.53 |
| N=32 Pilot | RRT-SVD (step 0) | 356.32M (-35.38%) | complete | 0.79762 | 0.98207 | 31.24 | 23.61 | 39.23 |
| N=32 Pilot | RRT-SVD (step 500) | 356.32M (-35.38%) | complete | 0.95577 | 0.99869 | 39.08 | 26.32 | 42.27 |
| N=64 Scaling | Official Teacher (40L) | 551.36M (0.00%) | complete | — | — | 41.28 | 26.87 | 48.29 |
| N=64 Scaling | CoM-Fold (step 1500) | 356.32M (-35.38%) | complete | 0.99285 | 0.99980 | 42.68 | 28.57 | 52.13 |
| N=64 Scaling | RRT-SVD (step 1500) | 356.32M (-35.38%) | complete | 0.97124 | 0.99930 | 39.54 | 24.88 | 45.73 |
| N=64 Scaling | CoM (step 3000) | 356.32M (-35.38%) | complete | 0.99403 | 0.99986 | 40.81 | 27.22 | 48.87 |
| N=64 Scaling | RRT (step 3000) | 356.32M (-35.38%) | complete | 0.97814 | 0.99957 | 39.66 | 24.15 | 48.77 |

## Table 3. CLIP ViT-B/16 (86.19M -> 55.97M) — Multi-Domain 2D Zero-Shot & Retrieval

| Model / Arm | Suite | Visual Params (Delta) | CIFAR-100 Top-1 (%) | CIFAR-100 Top-5 (%) | Flickr I2T R@1 (%) | Flickr I2T R@10 (%) | Flickr T2I R@1 (%) | Flickr T2I R@10 (%) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Official Teacher (ViT-B/16) | P1-5b | 86.19M (0.00%) | 68.36 | 89.45 | 82.20 | 99.00 | 62.08 | 91.90 |
| CoM-Fold (500 st) | P1-5b/c | 55.97M (-35.07%) | 48.89 | 80.40 | 48.80 | 81.40 | 32.74 | 72.38 |
| SharedFactor (500 st) | P1-5b | 55.97M (-35.07%) | 44.23 | 76.31 | 40.80 | 76.70 | 29.32 | 67.18 |
| SVD-LLM (500 st, non-loop) | P1-5c | 55.97M (-35.07%) | 66.83 | 90.93 | 71.70 | 95.30 | 53.70 | 88.28 |
| NonLoop_Pruned (500 st) | P1-5c | 57.84M (-32.89%) | 49.46 | 84.31 | 52.00 | 88.90 | 37.04 | 76.64 |
| RRT-SVD (500 st, base LR) | P1-5b | 55.97M (-35.07%) | 4.61 | 17.58 | 2.70 | 12.90 | 2.92 | 16.20 |
| RRT-SVD (500 st, 3x LR) | P1-5c | 55.97M (-35.07%) | 11.40 | 38.98 | 9.40 | 32.00 | 7.78 | 32.32 |
| RRT-SVD (2000 st, 3x LR) | P1-5c | 55.97M (-35.07%) | 25.44 | 59.89 | 20.70 | 56.70 | 15.28 | 48.52 |

## Table 4. COLIPRI Distillation Step Scaling (CT-RATE 1,564, Delta vs Official Teacher)

| Series | Step | Holdout Cos | ZS18 (%) | Delta ZS18 (pp) | LP18 (%) | Delta LP18 (pp) | CT->R R@10 (%) | R->CT R@10 (%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CoM-Fold (Legacy-658) | 500 | 0.98812 | 80.21 | -0.06 | 84.14 | -0.31 | 49.55 | 52.36 |
| CoM-Fold (Legacy-658) | 1000 | 0.98827 | 80.22 | -0.05 | 84.11 | -0.33 | 49.68 | 52.23 |
| CoM-Fold (Legacy-658) | 2000 | 0.98830 | 80.23 | -0.05 | 84.17 | -0.28 | 49.55 | 52.43 |
| CoM-Fold (Legacy-658) | 4000 | 0.98826 | 80.22 | -0.05 | 84.19 | -0.26 | 49.94 | 52.09 |
| CoM-Fold (Legacy-658) | 8000 | 0.98813 | 80.21 | -0.07 | 84.21 | -0.23 | 49.81 | 52.23 |
| RRT-SVD (Legacy-658) | 500 | 0.94229 | 78.60 | -1.68 | 82.94 | -1.50 | 35.36 | 40.80 |
| RRT-SVD (Legacy-658) | 1000 | 0.94562 | 78.67 | -1.61 | 82.98 | -1.46 | 36.25 | 42.06 |
| RRT-SVD (Legacy-658) | 2000 | 0.94978 | 78.80 | -1.47 | 83.06 | -1.39 | 37.40 | 42.99 |
| RRT-SVD (Legacy-658) | 4000 | 0.95484 | 78.99 | -1.28 | 83.14 | -1.31 | 39.13 | 44.25 |
| RRT-SVD (Legacy-658) | 8000 | 0.96040 | 79.10 | -1.18 | 83.21 | -1.24 | 40.54 | 45.58 |
| H6_top_8000 | 500 | — | 80.28 | +0.00 | 84.17 | -0.27 | 50.19 | 52.03 |
| H6_top_8000 | 1000 | — | 80.50 | +0.23 | 84.27 | -0.17 | 50.58 | 52.09 |
| H6_top_8000 | 2000 | — | 80.37 | +0.10 | 84.30 | -0.15 | 50.38 | 52.56 |
| H6_top_8000 | 4000 | — | 80.54 | +0.27 | 84.37 | -0.07 | 50.38 | 52.36 |
| H6_top_8000 | 8000 | — | 80.57 | +0.30 | 84.37 | -0.07 | 50.58 | 52.62 |

## Pipeline Readiness Snapshot

- Multi-source pool `active_ready`: `3088` volumes (`5750.0` GiB free on `4090s`)
- Scaling queue (`matrix_queue.json`): status=`manual_hold`, priority=`None`
- `P0-1c` queue (`queue_4090s.json`): status=`complete`
- Release pending items (`release.json`): `0`
