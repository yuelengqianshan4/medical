# CoM-Loop: Post-Hoc Harmonic Spectrum Folding for Looped 3D Medical Vision-Language Transformers

Official codebase for **`CoM-Loop`** (*Loop-Once, Transfer-Many*) and the full native-paper downstream baseline reproduction of **`COLIPRI-CRM / PrimusV1-M`** (`16 × EvaBlock`, `D = 864`, `145.29M` parameters; `arXiv:2510.15042`).

## 1. Overview

`CoM-Loop` converts a pretrained non-looped 16-layer 3D medical vision-language foundation encoder post-hoc into a genuinely parameter-compressed, weight-shared Looped Transformer:
- **Flagship `CoM-Loop 6×2` (`H_6x2`)**: `Prelude[0..1] + Core[6 shared layers]^2 + Coda[14..15]` (`97.88M` VLM / `97.69M` 3D segmentation = **`-32.63%` fewer parameters**).
- **Compact `CoM-Loop 4×3` (`H_4x3`)**: `Prelude[0..1] + Core[4 shared layers]^3 + Coda[14..15]` (`86.21M` = **`-40.66%` fewer parameters**).

### Core Methodological Pillars
1. **3D ViT Singular-Spectrum Inversion**: In isotropic 3D volumetric ViTs (`Primus / Eva-02`), `SwiGLU` MLP projections (`fc2/fc1`) constitute the true cross-layer singular-spectrum bottleneck (`67.3%` energy at `r=64`), whereas `Q/K` attention projections retain `98.8%` energy — inverted relative to 1D LLMs.
2. **Closed-Form Harmonic Odd-Even Spectrum Folding (`CoM-Fold`)**: Unequal-covariance (`H_1 != H_2`) 2-loop folding reduces in closed form to a single parallel-sum harmonic covariance `H_|| = H_1 (H_1 + H_2)^{-1} H_2`, and odd-even disjoint singular-mode splitting escapes the rank-`r` collinear ALS saddle to achieve **`0.9726` zero-training VLM cosine** (`0.9886` after `<15 min` unlabeled image-only self-alignment with `0` paired radiology reports).
3. **Signed Trajectory Readout Memory (`+0.086%` params)**: `h_out = h^(2) + delta * (h^(2) - h^(1))` with `delta in (-1, +0.35)` unifies early-loop high-frequency boundary retention (`delta < 0`) and damped latent trajectory extrapolation (`delta > 0`).

---

## 2. Repository Structure

```text
.
├── prepare.py, run.py, run.sh, setup_env.sh   # Official COLIPRI-Primus baseline entrypoints
├── trainers/
│   └── colipri_trainer.py                     # Native paper PretrainedTrainer_Primus_150ep
├── experiments/
│   ├── loop-v2/
│   │   ├── com_loop/                          # Phase-1 CoM-Fold + Stage-B unlabeled VLM alignment & CT-RATE / NoduleMNIST3D eval
│   │   └── com_loop_stagec/                   # Stage-C verbatim native-paper 150ep 3D segmentation (Lung, HepaticVessel, KiTS23)
│   └── score-audit/                           # Fold-0 leakage-free CT normalization & metric audit utilities
├── scripts/
│   ├── sync_cluster.sh                        # Multi-machine status / code push / metrics pull (A6000s + 4090s)
│   ├── bootstrap_4090s.sh                     # Idempotent uv Python 3.12 setup for 4090s (4x RTX 4090 48G)
│   └── run_multigpu_stagec.py                 # Portable multi-GPU parallel dispatcher for 150ep jobs & multi-seed runs
├── notes/                                     # Experiment specs, execution ledgers & forensic audits
└── outputs/engineer/                          # Verified lightweight JSON benchmarks (no weights or datasets)
```

> **Data & Weight Safety**: Model weights (`*.pt`, `*.safetensors`), volumetric datasets (`*.nii.gz`, `*.b2nd`, `*.npz`), and training caches are strictly excluded via `.gitignore` and remain on remote storage (`/data2/primus-baseline` on `A6000s`, `/data/ddw/primus-data` on `4090s`).

---

## 3. Multi-Machine & Multi-GPU Workflow (`A6000s` + `4090s`)

### Check Cluster GPUs & Disk Space
```bash
./scripts/sync_cluster.sh status
```

### Push Latest Code to `A6000s` and/or `4090s`
```bash
./scripts/sync_cluster.sh push all       # or: push A6000s | push 4090s
```

### Bootstrap Secondary `4090s` (`4 × RTX 4090 48G`) Environment
```bash
ssh 4090s "bash /data/ddw/primus-baseline/scripts/bootstrap_4090s.sh"
```

### Launch Parallel Multi-GPU Native-Paper `150ep` Runs
```bash
python3 scripts/run_multigpu_stagec.py \
  --root /data/ddw/primus-baseline \
  --out /data/ddw/primus-data/loop-v2/nnunet_stagec \
  --python /data/ddw/primus-baseline/.venv/bin/python \
  --gpus 0,1,2,3 \
  --jobs Hepatic:S0:17 Hepatic:H_6x2:17 KiTS23:H_6x2:17 KiTS23:H_4x3:17
```

### Pull Verified Lightweight JSON Metrics Back Locally
```bash
./scripts/sync_cluster.sh pull-metrics
```
