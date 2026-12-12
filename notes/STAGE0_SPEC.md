# Stage-0 Zero-Training Falsification Specification (`Loop-COLIPRI` Top 2)

> **Authorization**: Approved by user on 2026-12-08. Run **Stage-0 zero-training probes ONLY** first (do **not** launch Stage-1 training until `main` audits Stage-0 pass/fail metrics!).
> **Server & Safety**: `A6000s` ONLY. Do NOT edit existing baseline files; put new standalone scripts under `/home/root123/ddw/primus-baseline/experiments/loop-v2/`, all heavy/temp outputs under `/data2/primus-baseline/loop-v2/stage0/` (NEVER write to `/`, only `55G` free!), reuse `/home/root123/ddw/primus-baseline/.conda/envs/primus/bin/python`. Sync lightweight JSONs + report to local `outputs/engineer/`.
> **Live GPU Note (`Wed Dec 9 13:48:37 2026`)**: GPU 0 currently has `52.1 GiB` free (`compete/bin/python` uses `45.7 GiB` at `100%` util); GPU 1 has `21.6 GiB` free (`100%` util). Stage-0A (`SymBasis`) runs cleanly on **CPU** (exact match to `half-init.json`!). Before running Stage-0B (`FocusLoop`) GPU timing microbenchmark, re-check `nvidia-smi` and record exact GPU utilization/contention alongside all timing numbers.

---

## Stage-0A: `SymBasis-Loop3D v2` (Priority #1, CPU FP32/FP64, Target `≤ 3 min`)

1. **Exact Anchor Alignment**:
   - Load official `COLIPRI-CRM` (`/data2/primus-baseline/weights/model.safetensors`, all 581 keys).
   - Reuse the EXACT crop loader, preprocessing, final `eva.norm`, and 4 crops from `experiments/pass-depth/cases.json` (`case_00000`–`case_00003`) used by `experiments/middle_init.py` / `experiments/loop-audit/half-init.json`!
   - First **reproduce `Half-Param (5,9,13)` = `0.48500`** on those 4 crops to prove 100% metric alignment; also evaluate an extra 8 independent training crops (12 crops total) for stability.
2. **23-Tensor Co-Permutation Implementation & Unit Tests** (on `blocks[2..13]`, reference layer `l_ref = 7`):
   - **SwiGLU (`2,304` hidden units)**: Hungarian matching (`scipy.optimize.linear_sum_assignment`) maximizing joint inner product over `mlp.fc1_g.{w,b}`, `mlp.fc1_x.{w,b}`, `mlp.norm.{w,b}`, `mlp.fc2.w^T`. Co-permute ALL 7 tensors (`fc1_g.{w,b}`, `fc1_x.{w,b}`, `mlp.norm.{w,b}` rows; `fc2.w` cols); leave `fc2.bias` untouched.
   - **12-Head 3D-RoPE (`12 × 72 = 864`)**: `12×12` Hungarian matching keeping 72-dim head interiors intact. Co-permute ALL 8 tensors (`q_proj.{w,b}`, `k_proj.w` [no bias], `v_proj.{w,b}`, `attn.norm.{w,b}` rows; `proj.w` cols); leave `proj.bias`, `norm1`, `norm2`, `gamma_1`, `gamma_2` untouched.
   - **Mandatory Unit Tests**:
     - Round-trip inverse permutation: `max |Δ| == 0.0` across all 23 tensors.
     - Functional invariance (`eval()`, no DropPath): single-block & full 16-block output `rel L2 < 1e-6` in FP32 (`< 1e-12` in FP64 if tested). **Must PASS before proceeding to SVD!**
3. **12×12 Depth-Gram SVD (`B = 2, 3, 4` spectrum + `B = 3` main comparison)**:
   - Compute per-tensor-family `12×12` depth Gram SVD on the 11 linear/bias tensor families (`q_proj.{w,b}`, `k_proj.w`, `v_proj.{w,b}`, `proj.{w,b}`, `fc1_g.{w,b}`, `fc1_x.{w,b}`, `fc2.{w,b}`), keeping per-depth `norm1/norm2/attn.norm/mlp.norm/gamma_1/gamma_2` (and also report what happens if those norms/gammas are interpolated with degree-3 Chebyshev!).
   - Compare ALL of the following on the exact 4 `half-init.json` crops (+ 8 extra stability crops):
     - `Half-Param (5,9,13)` (anchor `0.48500`)
     - **`Unaligned B=3` (`Basis Sharing`)**: (i) discrete optimal coefficients; (ii) degree-3 Chebyshev continuous $\alpha(t)$ at `R=12` and `R=8`
     - **`Co-Permuted Aligned B=3` (`SymBasis-Loop3D v2`)**: (i) discrete optimal coefficients; (ii) degree-3 Chebyshev continuous $\alpha(t)$ at `R=12` and `R=8`
     - Also log singular-value energy capture (`B=2, 3, 4`) before vs. after permutation alignment!
     - *(Optional bonus diagnostic if fast)*: also check `B=4` (`73.5M`, `-49.4%`) L2 in case `B=3` is borderline.
4. **Multimodal `COLIPRI` Semantic Preservation Probe (`cos_VLM`)**:
   - Feed final normalized encoder tokens `[B, 8000, 864]` through the frozen `image_encoder.projector` (`Conv3d 864→768, k=1`) + `image_encoder.pooler` (`768`-dim attention pooling, matching COLIPRI's exact pooling — verify exact forward from `model.safetensors` / installed packages; if `pooler` exact query convention isn't packaged, report BOTH standard mean-pooled `projector` cosine AND `pooler` attention-pooled cosine!).
   - Measure cosine similarity $\cos_{\text{VLM}}$ between each looped candidate and the original 16-layer `COLIPRI-CRM` encoder!
5. **Stage-0A Pass/Fail Gate**:
   - **PASS** iff: (1) Permutation invariance unit tests PASS; (2) Aligned `B=3` (discrete & continuous `R=12`) dense feature `rel L2 < 0.291` (`≥40%` below `0.48500`); (3) Aligned `B=3` beats Unaligned `B=3` by **`≥ 15%` relative L2 reduction**; (4) $\cos_{\text{VLM}} \ge 0.95$.

---

## Stage-0B: `FocusLoop-3D v2` (Priority #2, Target `≤ 5 min`)

1. **Dense-Limit Equivalence Unit Test**:
   - Implement `EvaAttention.forward_focused(x_Q, x_M, idx_Q, idx_M, attn_bias)` reusing exact `COLIPRI` `EvaBlock` weights and indexing the original `(w,h,d)` `20³` 3D RoPE table.
   - Verify at dense limit (`K=M=8,000`, original & shuffled indices, `attn_bias=0`): FP32 `eval()` logits `rel L2 < 1e-6`, AND fixed-seed backward gradients (`dx`, `dW`) match native `EvaBlock` (`rel L2 < 1e-5`).
2. **Real GPU Kernel & Wall-Clock Microbenchmark (on `A6000s`, recording live `nvidia-smi` contention!)**:
   - Benchmark 7 dense blocks (`Prelude[0..1] + Core[4,7,10](r=1) + Coda[14..15]`) + 9 sparse blocks (`K=1024, M=2024`, `r=2,3,4`) vs native 16 dense blocks (`batch=1` FP16/BF16 inference & `batch=2` training) under `torch.compile`:
     - Test BOTH (a) explicit `[B, 12, 1, 2024]` float volume-multiplicity bias $+\gamma_h \ln(m_c)$ AND (b) zero-mask augmented `K`-channel fallback (if explicit bias falls back to non-fused Math SDPA!).
     - Record exact SDPA backend triggered, graph breaks (`0` target), peak allocated/reserved VRAM, and steady-state encoder speedup (**Gate: `≥ 1.35×` single-crop encoder forward speedup**; note GPU contention if any!).
3. **Task-Agnostic Unsupervised Latent Saliency Token-to-Voxel Recall Audit**:
   - On `40` lesion-bearing KiTS23 fold-0 training crops (using frozen `COLIPRI-CRM` `Prelude[0..1] + Core[4,7,10](r=1)`, zero fine-tuning!), compute the unsupervised saliency score:
     `s_i = ZScore(||H^(1)_i - Z_pre_i|| / (||Z_pre_i|| + eps)) + ZScore(max_{j in N_3x3x3(i)} [1 - cos(H^(1)_i, H^(1)_j)])`.
   - Project selected `Top-1,024` tokens back to `160³` voxels (`8³ = 512` voxels/token) and report stratified voxel recall on:
     - All tumor voxels, `1.15–5mm` tumor boundary band voxels, `≤4 cm` small tumor voxels, cyst voxels — compared directly against `Random-1024`, `Uniform-1024`, and `GT Oracle-1024` upper bound!
   - Also compute zero-training `COLIPRI` `projector/pooler` $\cos_{\text{VLM}}$ for `FocusLoop-3D v2` vs original 16-layer `COLIPRI-CRM`.
   - **Gate**: Tumor & `1.15–5mm` boundary voxel recall `≥ 92%` AND $\cos_{\text{VLM}} \ge 0.93$.

---

## Deliverables
- Remote scripts: `/home/root123/ddw/primus-baseline/experiments/loop-v2/stage0_symbasis.py` and `stage0_focusloop.py`
- Remote raw JSONs: `/data2/primus-baseline/loop-v2/stage0/{symbasis,focusloop}_stage0.json`
- Local synced evidence:
  - `/Users/moon/.gemini/antigravity/scratch/superaris-workspace/outputs/engineer/stage0_symbasis.json`
  - `/Users/moon/.gemini/antigravity/scratch/superaris-workspace/outputs/engineer/stage0_focusloop.json`
  - `/Users/moon/.gemini/antigravity/scratch/superaris-workspace/outputs/engineer/STAGE0_RESULTS.md` (concise, honest PASS/FAIL verdict table + exact numbers + commands!)
- End reply with `STAGE0_ENGINEER_DONE`.
