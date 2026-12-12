# Engineer Brief: CPU Prep & Queueing of 5-Min 3D Classification Suite (`classify_vlm_nodule3d`)

- **SuperARIS Handle**: `prep-classify-roi0-and-nodule3d`
- **Deliverable**: `/Users/moon/.gemini/antigravity/scratch/superaris-workspace/.aris/workbench/outputs/engineer/CLASSIFY_ROI0_NODULE3D_QUEUED.md`
- **Hard Safety Rule**: **ZERO GPU TOUCH** during preparation (`wave3_e2_v2_75ep` is currently running on GPU 1 at Step 1,550+ — do NOT interrupt or touch any running worker!). Run all tests strictly with `CUDA_VISIBLE_DEVICES=""`.

## Tasks
1. **Stage `nodulemnist3d.npz` (`~28 MB`) on `/data2`**:
   - Download official MedMNIST v2 `nodulemnist3d.npz` (`https://zenodo.org/records/10519652/files/nodulemnist3d.npz`) to `/data2/primus-baseline/loop-v2/datasets/nodulemnist3d.npz` and verify splits (`train_images` 1158, `val_images` 165, `test_images` 310 of shape `28x28x28`, binary malignancy labels).
2. **Implement `/home/root123/ddw/primus-baseline/experiments/loop-v2/stage3_iter2/classify_iter2.py`** (total GPU runtime `<= 6 min`, writing `/data2/primus-baseline/loop-v2/stage3-iter2/Classification/vlm_and_nodule3d.json` with `"status": "complete"`):
   - **Part A (`ROI #0` — Un-finetuned Shallow `Stage-I S2a_aligned` VLM & Clinical Probe Control, `~90s`)**:
     - Reuse the exact evaluation functions/protocol of `experiments/loop-v2/stage3_clean/transfer_vlm.py` (`Wave2/vlm.json`) to evaluate un-finetuned `/data2/primus-baseline/loop-v2/stage2/S2a/aligned.safetensors` (`StageI_S2a_aligned`, `73.47M`, `L8`) alongside `Official_CRM` (`145.29M`, `L16`) and `StageI_v2_Clean` (`73.50M`, `L8`, `L12`, `L16`) on:
       1. KiTS23 311-crop `cos_attn` and `cos_proj`;
       2. Thoracic `2mm 192^3` (`val26` `"Lung tumor."` zero-shot AUROC, `all112` 3-prompt average zero-shot AUROC, `val26` L2-logistic linear-probe AUROC);
       3. KiTS23 98-val clinical linear probes (`Cyst`, `ccRCC`, `ISUP_high`).
   - **Part B (`NoduleMNIST3D` Standard 1,633-Case 3D CT Lung Nodule Malignancy Classification, `~4 min`)**:
     - Preprocess `28^3` nodules via trilinear upsampling to `64^3` (`8^3 = 512` 3D RoPE tokens, intensity scaled `[0, 255] -> [-1.0, 1.0]`).
     - **Track B1 (Frozen 3D Representation Linear Probe)**: Extract both `COLIPRI AttentionPool1D (768d)` and `encoder mean-pooled (864d)` features on `1158 train / 165 val / 310 test` for `Official_CRM (L16)`, `Pruned_S2 (L8)`, `StageI_S2a_aligned (L8)`, and `StageI_v2_Clean (L8, L12, L16)`; select best L2 regularization `C` on `165 val` AUROC and report `310 test` **AUROC, ACC, Balanced-ACC, and feature-extraction latency**.
     - **Track B2 (Matched 300-Step End-to-End 3D Classification Fine-Tuning, `B=32`, Seed 17)**: Identical augmented sample stream (random 3D flips + 90-deg axial rotations), class-balanced `BCEWithLogitsLoss`, LP-FT schedule (`Steps 1..60`: frozen encoder under `no_grad`, linear head `lr=1e-3`; `Steps 61..300`: head `lr=5e-4` cosine decay, encoder `lr=1e-4` with 30-step linear ramp `61..90`), comparing `S0 (Official_CRM, 145.3M)`, `S2a (StageI_S2a_aligned, 73.5M)`, and `ElasticLoop (StageI_v2_Clean, 73.5M, convex multi-exit (L16 + 0.25*L12 + 0.20*L8)/1.45)`. Select checkpoint on `165 val` AUROC (checked every 60 steps) and report held-out `310 test` **AUROC, ACC, and inference latency** (for `ElasticLoop`, report `L8`, `L12`, `L16`, plus confidence-routed early exit calibrated on `165 val`!).
3. **Pass CPU Unit Tests & Queue Between `wave3_e2_mid_eval` and `wave3_e2_v2_150ep`**:
   - Run `CUDA_VISIBLE_DEVICES=""` `unit_tests_iter2.py` so `check_tests()` matches all `.py` hashes.
   - Add `Job("classify_vlm_nodule3d", ("classify_iter2.py",), ("Classification/vlm_and_nodule3d.json",), ("wave3_e2_mid_eval",), (1, 0), 1200)` in `run_iter2_queue.py` right after `wave3_e2_mid_eval` (and if GPU 0 frees up earlier, allow `classify_vlm_nodule3d` to run even before `wave3_e2_mid_eval` by setting `needs=()` and placing it right after `wave3_e2_mid_eval` in `JOBS` order so GPU 0 can steal it immediately if idle, while GPU 1 runs it right after `wave3_e2_mid_eval` before `wave3_e2_v2_150ep`!).
   - Safely add `"classify_vlm_nodule3d": {"status": "pending"}` to `queue_status.json` and hot-restart ONLY the `scheduler` process inside `screen stage3_iter2` **without touching the running `wave3_e2_v2_75ep` worker**!
4. Write receipt to `/Users/moon/.gemini/antigravity/scratch/superaris-workspace/.aris/workbench/outputs/engineer/CLASSIFY_ROI0_NODULE3D_QUEUED.md` and run `superaris report --id prep-classify-roi0-and-nodule3d --outcome completed`.
