# 2026 Top-Venue Baselines Spec (`P0-1` Extension)

Pure competitor additions to the `P0-1` equal-budget benchmark (`outputs/engineer/com-loop-p01/P0_1_EQUAL_BUDGET_BENCHMARK.json`). **Do not modify `CoM-Fold` (`H_6x2_clean`) or re-run sealed anchors.**

## 0. Reproduction Principles & Hard Fairness Boundaries

1. **Strict Faithfulness**: Follow each paper and official repository verbatim. Use each method's own published/default hyperparameters, optimizer, LR schedule, and structural conventions. Do **not** add `CoM-Fold` components (no Stage-A Anderson–Duffin folding, no `REPAIR` buffers, no `Memory` gate, no odd/even rank splitting) and do **not** tune or invent extra tricks for either baseline.
2. **Hard `P0-1` Fairness Boundaries** (100% matched to `H_6x2_clean` in `P0_1_EQUAL_BUDGET_BENCHMARK.json`):
   - **Teacher**: `Official_CRM` (`PrimusV1-M`, `144,085,536` encoder params; `teacher_sha = 97d66586507d1f48577b5149777d02e12d25787435a2a295cac5563df9291c14`; `16` EVA blocks, `d = 864`, MLP width `2304`, `down.proj + eva.norm = 444,960`, per-block `8,977,536` = `8,957,952` 2D + `19,584` 1D).
   - **Parameter Budget**: Total unique encoder parameters **`≤ 96,670,080`** (`≤ 67.09%` of teacher).
   - **Calibration Data**: Same `96` unlabeled CT scans (`32` each from KiTS/Lung/Hepatic, `192³`, zero overlap with eval).
   - **Distillation Data & Budget**: Same locked `2,000` unlabeled teacher-cached views (`658` patients, `target_sha = c6f5aebc9845db4fe5a13eef7fe3636d62e94d4bf00bcf78fbecf50a17f8f456`), **`0` text reports**, **`500` optimizer steps**, `batch_size = 4`, `seed = 17`, primary endpoint = **`step500`**.
   - **Monitor Holdout**: Same `24` fixed `192³` scans logged every `25` steps (monitor-only; never used for model/hyperparameter selection).
   - **Evaluation**: Same `CT-RATE` (`1,564` RadGenome vols / `1,304` patients: `ZS18`, `ZS16`, `Lung Nodule ZS`, `CT→Report R@10`, `Report→CT R@10`, `LP18_converged` `max_iter=2000`, `LP18_legacy350`, paired `B=10,000` patient bootstrap vs `Official_CRM` and `H_6x2_clean`) + `NoduleMNIST3D` 3-seed `{17, 29, 43}` (`AUROC`, `AUPRC`, `ACC`, `BalACC`, `Sens/Spec` at `logit≥0`, Youden-J, `Sens@80%Spec`, `Sens@85%Spec`).

---

## 1. Baseline A: Retrofitted Recurrence (`RetroRec_2x6x2_clean`)

- **Primary Sources**:
  - Paper: McLeish et al., *Teaching Pretrained Language Models to Think Deeper with Retrofitted Recurrence*, COLM 2026 (`arXiv:2511.07384`).
  - Official Repo: `github.com/mcleish7/retrofitting-recurrence` (specifically `convert_pretrained_model/convert_llama.py`, `convert_pretrained_model/raven_modeling_minimal_llama.py`, `train.py`, `shells/llama.sh`, `shells/tinyllama.sh`, `shells/olmo.sh`, `paper_plots/scheduling_options.py`) + HF config `smcleish/Recurrent-Llama-3.2-2-4-2-untrained/config.json`.

### 1.1 Model Surgery & Exact Parameter Budget
- **Layer Selection Rule** (Paper Sec. 3 p. 3–4, App. C.1.1 Fig. 12–13, App. E Table 9; `convert_llama.py:98-136, 204-215`):
  - Partition into `(P, R, C)` = `(prelude, recurrent_core, coda)` with **direct weight copy** (no averaging, no SVD, no ShortGPT pruning—Fig. 13 shows their early-prelude / late-core-and-coda rule beats ShortGPT).
  - Take the first `P` layers `[0..P-1]` as prelude, last `C` layers `[L-C..L-1]` as coda, and the `R` layers immediately preceding the coda `[L-C-R..L-C-1]` as the recurrent core; drop the intermediate layers `[P..L-C-R-1]`.
- **Budget-Matched `(P, R, C)` on 16-Block `PrimusV1-M`**:
  - `11` blocks + linear adapter = `100,690,848` (`> 96,670,080`, ineligible).
  - `10` blocks + linear adapter = **`91,713,312`** (`≤ 96,670,080`, `-36.35%` vs teacher).
  - Canonical symmetric `(P, R, C) = (2, 6, 2)`:
    - **Prelude (`P=2`)**: copy teacher `eva.blocks[0, 1]`
    - **Recurrent Core (`R=6`)**: copy teacher `eva.blocks[8, 9, 10, 11, 12, 13]` (dropped: `[2, 3, 4, 5, 6, 7]`)
    - **Coda (`C=2`)**: copy teacher `eva.blocks[14, 15]`
    - **Exact params**: `444,960` (`down.proj + eva.norm`) `+ 10 × 8,977,536` (`blocks`) `+ 1,492,992` (`adapter`) `= 91,713,312`.
    - Matches `Llama (2,4,2)` prelude/coda width and gives exact teacher depth `2 + 6×2 + 2 = 16` at `test_rec = 2`.

### 1.2 Forward Pass, Input Injection & Normalization
- **Norm Inheritance** (Paper Sec. 3 p. 4): Inherit the converted model's native block norms and remove Huginn's extra/dual final norms. Keep `PrimusV1-M` EVA block norms (`norm1`, `norm2`, `attn.norm`, `mlp.norm`, `gamma_1`, `gamma_2`) and single terminal `eva.norm` untouched.
- **Input Injection Linear Adapter** (Paper Sec. 3 p. 3; `raven_modeling_minimal_llama.py:483, 762`; HF `config.json`: `"bias": false`):
  - `adapter = nn.Linear(2 * 864, 864, bias=False)` (`1,492,992` params).
  - **Initialization**: PyTorch default `nn.Linear` init (`kaiming_uniform_(a=sqrt(5))`, seeded with `17`) — matches official `convert_llama.py:144-148` where `RavenPreTrainedModel._init_weights` is a no-op and `weight_mapping` leaves `adapter` at default init.
- **Initial Recurrent State $s_0$** (Paper Sec. 3 p. 3; `raven_modeling_minimal_llama.py:725, 884-893`; `train.py:249-261`; HF `config.json`):
  - `s_0 ~ trunc_normal_(mean=0.0, std=0.008703882797784892, a=-3*std, b=3*std)`, `embed_scale = 1.0`, `test_time_noise = 0`.
  - For deterministic evaluation, draw `s_0` using a fixed per-call CPU/CUDA generator seeded with `17` when `not self.training`.
- **Execution** (Paper Sec. 3 p. 3; `raven_modeling_minimal_llama.py:665-688, 725-766`):
  ```python
  e, rope, _ = positioned(self.eva, self.down(x))
  for b in self.prelude: e = b(e, rope=rope)
  s = initialize_state(e)
  with torch.no_grad():
      for _ in range(n_no_grad):
          s = run_core(self.adapter(torch.cat([s, e], dim=-1)), rope)
  for _ in range(k_with_grad):
      s = run_core(self.adapter(torch.cat([s, e], dim=-1)), rope)
  for b in self.coda: s = b(s, rope=rope)
  return self.eva.norm(s)
  ```
  - No `REPAIR` buffers, no `Memory` gate.

### 1.3 Recurrence Curriculum, Sampling & Truncated BPTT
- **Schedule** (Paper Sec. 4.3.2 p. 7, App. C.2 Fig. 16 & 19; `train.py:585-595, 703-723`; `shells/llama.sh:14`, `shells/olmo.sh:3`, `shells/tinyllama.sh:13`):
  - Default **`1-sqrt` curriculum** over the first **`75%`** of training steps (`warmup_steps = ceil(0.75 * 500) = 375`), constant thereafter (`steps 376..500`).
  - Target `max_mean_rec = 4` (official default in `shells/llama.sh:14`, `shells/olmo.sh:3`, `shells/tinyllama.sh:13, 24`, Table 1).
  - Exact step value (`paper_plots/scheduling_options.py:24, 30-39`, `train.py:705, 714-716`):
    $$\bar{r}(t) = \max\!\left(1,\; \left\lceil 4 \cdot \left(1 - \sqrt{1 - \min(t, 375)/375}\right) \right\rceil\right)$$
    giving $\bar{r}=1$ (`1..164`), $2$ (`165..281`), $3$ (`282..351`), $4$ (`352..500`); mean $\bar{r} = 2.408$ across `500` steps.
- **Poisson–Lognormal Depth Sampler & Truncated BPTT** (`train.py:678-722`, Paper Sec. 3 p. 3 & App. B p. 18):
  - `max_backprop_depth = 8` (capped at `s = min(8, r_bar)` when `r_bar < 8`, per `train.py:718-720`).
  - `t_off = max(r_bar - s, 0)`, `sigma = 0.5`, `mu = log(t_off + s) - sigma**2 / 2`.
  - Deterministic step seed `514229 + step` (`train.py:686`): `rate ~ LogNormal(mu, sigma)`, `p = Poisson(rate) + 1`.
  - `n_no_grad = clamp(p - s, min=0)`, `k_with_grad = min(s, p)`.

### 1.4 Optimization & LLM→3D-ViT Minimal Mapping
- **Optimizer** (Paper Sec. 4.3.1 Fig. 4, App. B p. 18, App. D p. 39; `train.py:338-389`; `shells/llama.sh:14`):
  - **Muon (`SingleDeviceMuonWithAuxAdam` from `github.com/KellerJordan/Muon`, exact repo in Paper Footnote 2)**:
    - **Body 2D weights** (all 2D linear matrices in `prelude`, `adapter`, `core_block`, `coda`): Muon with `lr = 1e-3`, `weight_decay = 1e-4`, `momentum = 0.95`, `nesterov = True`, `ns_steps = 5`.
    - **1D params & stem** (all norms, biases, `gamma_1`, `gamma_2`, `eva.norm.*`, `down.proj.*`—mirroring `wte` + norms in `train.py:373-388`): Aux AdamW with `lr = 5e-5`, `betas = (0.9, 0.95)`, `eps = 1e-8`, `weight_decay = 1e-4`.
  - **LR Schedule** (`train.py:568-574`; `shells/llama.sh:14`): `warmup_stable_decay` with `warmup = 0.0025` (`ceil(0.0025*500) = 2` steps), `cooldown = 0.6` (`300` steps linear decay), `min_lr_ratio = 0.001`.
  - **Grad Clip & Precision**: Global `max_grad_norm = 1.0`, `bfloat16` autocast (`no_amp = false`), per-block activation checkpointing (`preserve_rng_state = True`).
- **Minimal LLM→3D-ViT Mapping**:
  - Replace next-token cross-entropy (`L_CE`) with the locked report-free `P0-1` image distillation objective (`aligncom._forward` / `_objective` on the `2,000`-view cache, `batch_size = 4`, `500` steps).
  - No causal mask / KV cache (standard bidirectional 3D ViT RoPE).
- **Test-Time Recurrence Evaluation** (Paper Sec. 4.3.2 p. 8; `raven_modeling_minimal_llama.py:880`; `multi_recurence_eval.py:58-59`):
  - **Primary**: `test_rec = 4` (`n=4, k=0`, matching `mean_recurrence = 4` default).
  - **Iso-FLOP Reference**: `test_rec = 2` (`n=2, k=0`, effective depth `16` = exact teacher & `CoM-Fold` FLOPs).
  - Log `test_rec ∈ {1, 2, 4, 8}` on the 24-scan holdout and CT-RATE `ZS18`/`R@10` (forward-only) to verify whether test-time depth scaling holds under 500-step 3D CT distillation.

---

## 2. Baseline B: SharVeT (`SharVeT_k8_clean`)

- **Primary Sources**:
  - Paper: Yun et al., *SharVeT: Similarity-aware Parameter Sharing with Vector-based Tuning for Efficient LLM Compression*, ACL 2026 Long (`2026.acl-long.2213`, pp. 47921–47937).
  - Official Repo: `github.com/snudatalab/SharVeT` (`run/test.yaml`, `src/similarity.py`, `src/calib.py`, `src/group.py`, `src/utils.py`, `src/model_factory.py`, `src/models/model_utils.py`, `src/train.py`).

### 2.1 Module Partitioning (`share_part` vs `private_part`)
- **Official Mapping** (`run/test.yaml:17-25`; `src/model_factory.py:72-110`):
  - `share_part` (clustered across all `L = 16` layers into `k` groups):
    - `q` → `attn.q_proj` `(864 → 864)`
    - `k` → `attn.k_proj` `(864 → 864)`
    - `v` → `attn.v_proj` `(864 → 864)`
    - `gate` → `mlp.fc1_g` `(864 → 2304)`
    - `up` → `mlp.fc1_x` `(864 → 2304)`
  - `private_part` (singleton group `[[0], ..., [15]]`, individually SVD-compressed with its own `SharvetBasis` + `Coefficient`):
    - `o` → `attn.proj` `(864 → 864)`
    - `down` → `mlp.fc2` `(2304 → 864)`
  - Original linear biases (`q_proj`, `v_proj`, `proj`, `fc1_g`, `fc1_x`, `fc2`) are preserved frozen on `Coefficient` (`model_utils.py:87`); `include_bias_in_similarity = False` (`run/test.yaml:13`).

### 2.2 Stage 1: Similarity-Aware Grouping (`src/similarity.py`, Paper Sec. 3.2 Eq. 5–8)
For each module type `t ∈ share_part` across all `L = 16` teacher blocks (`eva.blocks[0..15]`):
1. **Structural Similarity $S_s$** (`similarity.py:102-175`, Eq. 7):
   - Pairwise weight cosine: $C_{ij} = \cos(\mathrm{vec}(W_i), \mathrm{vec}(W_j))$.
   - Pairwise inverse Frobenius distance: $D_{ij} = (\|W_i - W_j\|_F + 10^{-8})^{-1}$.
   - Exponential normalization ($\gamma_C = 1, \gamma_D = 10$ per `similarity.py:157, 173-175`):
     $$S_s(i,j) = \tfrac{1}{2}\Big[\big(1 - e^{-(C_{ij}+1)}\big) + \big(1 - e^{-D_{ij}/10}\big)\Big].$$
2. **Functional Similarity $S_f$** (`similarity.py:33-56, 177-213`, Eq. 8 & App. B Eq. 16):
   - **Minimal LLM→3D-ViT Mapping**: In `similarity.py:42-56`, `samples` are `max_tokens = 2048` input token embeddings (subsampled with `torch.manual_seed(2023)`). On `PrimusV1-M`, extract the stem token embeddings `positioned(eva, down(x))[0]` (`d = 864`) over the `96` calibration scans and subsample `2,048` tokens (`seed = 2023`) to form `X_C ∈ R^{2048 × 864}`.
   - Project `X_l = X_C W_l^T`, column-center `X_l^c = X_l - mean(X_l, dim=0)`, form `K_l = X_l^c (X_l^c)^T`, compute linear CKA:
     $$S_f(i,j) = \frac{\sum K_i \odot K_j}{\sqrt{\big(\sum K_i \odot K_i\big)\big(\sum K_j \odot K_j\big)}}.$$
3. **Joint Similarity & Spectral Clustering** (`similarity.py:64-66, 215-234`, Eq. 5–6):
   - $S(i,j) = 1 - (1 - S_s(i,j))(1 - S_f(i,j))$, with $S(i,i) = 1.0$.
   - `SpectralClustering(n_clusters=k, affinity='precomputed', random_state=17).fit_predict(S)`.
   - **Number of groups $k$**: Paper App. C (p. 13) specifies `k ∈ [L/3, L/2]` (`run/test.yaml` uses `15` for `L=32`, i.e., `≈ L/2`). For `L = 16`, fix **`k = 8`** (`L / 2`, exact canonical midpoint/upper bound matching `15/32`; no search on eval).

### 2.3 Stage 2: Adaptive Parameter Allocation & Calibration-Weighted SVD (`src/utils.py`, `src/calib.py`, `src/group.py`)
- **Hyperparameters** (`run/test.yaml:12, 14, 28`; Paper Sec. 3.3 Eq. 9–11):
  - `strategy = "similarity"`, `minimum_basis_ratio` $\mu = 0.9$ (`run/test.yaml:28`).
  - `compression_ratio = 33.2` ($\alpha = 1 - 33.2/100 = 0.668$).
    - **Exact budget check**: `down+eva.norm+16×1D = 758,304`, `identity_vectors = 119,808`. At `CR = 33.2%`, `deployed ≈ 96.48M–96.52M` and `unabsorbed ≈ 96.52M–96.56M`, **strictly `≤ 96,670,080` even before absorbing $\Sigma$** (if a specific spectral partition ever pushes unabsorbed `> 96,670,080`, step deterministically to `CR = 33.3%`, giving `~96.48M`).
- **Exact Rank Allocation Formula** (`src/utils.py:77-152`):
  - For each group $g$ of size $Z = |g|$ in module $(d_i, d_o)$:
    - Baseline rank $r_0(g) = \lfloor \alpha d_i d_o Z / (d_i + d_o Z) \rfloor$, floor $r_{\min}(g) = \mu \cdot r_0(g)$.
    - Intra-group mean similarity $\bar{s}_g = \mathrm{mean}_{i < j \in g} S(i,j)$ for $Z > 1$ (and $-1$ for singletons $Z=1$, which receive `additional_basis = 0` per `utils.py:101-141`).
    - Inverse-similarity weight $w_g \propto 1/(\bar{s}_g + 10^{-8})$ normalized over $Z > 1$ groups; `additional_basis(g) = floor(remaining_params * w_g) // (d_i + d_o Z)`.
    - Final rank $r_g = \min\big(\lfloor r_{\min}(g) + \mathrm{additional\_basis}(g) \rfloor,\; d_i,\; d_o Z\big)$ (clamped at $\min(d_i, d_o Z)$ for valid SVD).
  - For `private_part` (`o`, `down`, $Z=1$): $r = \lfloor \alpha d_i d_o / (d_i + d_o) \rfloor$ (`utils.py:70-74`).
- **Cholesky-Whitened Joint SVD** (`src/calib.py:9-85`, `src/group.py:45-124`):
  - Accumulate uncentered FP32 input second moments $C_l = \sum X_l^T X_l$ on the **`96` calibration scans (`192³`)** for the 4 distinct input hooks per block: `attn.k_proj` (shared by `q, k, v`), `attn.proj` (`o`), `mlp.fc1_x` (shared by `gate, up`), `mlp.fc2` (`down`).
  - For each group $g$: $H_g = \sum_{l \in g} C_l$ (FP64); compute upper-triangular $S_g = \mathrm{cholesky}(H_g)^T$ (if non-PD, shift diagonal by $(-\lambda_{\min} + 7\times 10^{-6})I$, exact `calib.py:78-81`), $S_g^{-1} = \mathrm{inv}(S_g)$.
  - Concatenate transposed weights $\bar{W} = [W_{l_1}^T, \dots, W_{l_Z}^T] \in \mathbb{R}^{d_i \times d_o Z}$ (FP64), compute SVD $S_g \bar{W} = U \Sigma V^T$.
  - Store group-shared frozen `Basis` weight $(S_g^{-1} U)[:, :r_g]^T \in \mathbb{R}^{r_g \times d_i}$ (**one shared `nn.Parameter` storage per group**), per-layer trainable `sigma` $= \Sigma[:r_g]$, per-layer trainable `identity_vector` $= \mathbf{1}_{d_i}$, and per-layer frozen `Coefficient` weights $V_l^T[:r_g, :]^T \in \mathbb{R}^{d_o \times r_g}$.

### 2.4 Stage 3: Dual-Vector Refinement & Distillation (`src/models/model_utils.py:50-84`, `src/train.py:83-226`)
- **Forward Parameterization** (`model_utils.py:63-69`, Paper Sec. 3.4 Eq. 12):
  ```python
  U = self.basis.weight                    # (r_g, d_i), frozen & shared across group
  U_sigma = (U.T * self.sigma).T           # (r_g, d_i), per-layer trainable sigma (r_g,)
  I_U_sigma = U_sigma * self.identity_vector  # (r_g, d_i), per-layer trainable lambda (d_i,)
  out = F.linear(F.linear(x, I_U_sigma), coeff.weight, coeff.bias)
  ```
  - **Trainable Parameters ONLY** (`train.py:94-101`): all `sigma` and `identity_vector` vectors across the `7 × 16 = 112` modules (`224` 1D tensors, `~165K` trainable params total). All `Basis`, `Coefficient`, norms, biases, `down.proj`, `eva.norm` stay **frozen**.
  - **Deployment Absorption** (Paper Sec. 3.4 p. 5): At checkpoint audit/export, report both unabsorbed training param count and absorbed count (absorbing `diag(sigma)` into `Coefficient.weight`, exact algebraic identity).
- **Optimizer & LR Schedule** (`run/test.yaml:31-42`, `src/train.py:103-109, 176-183`):
  - `AdamW(vera_params, lr=1e-3, weight_decay=0.01, betas=(0.9, 0.999), eps=1e-8)`.
  - `LinearLR(optimizer, start_factor=1.0, end_factor=0.8, total_iters=500)`.
  - `max_grad_norm = 1.0`, `bfloat16` autocast (replacing `fp16` `GradScaler` to match `P0-1` Blackwell/A6000 BF16 stability without changing optimization math).
- **Refinement Objective (Minimal LLM→3D-ViT Mapping)** (`run/test.yaml:35-38`, `src/train.py:113-210`, Paper Sec. 3.4 Eq. 13–15):
  - Official LLM objective: $\mathcal{L} = \mathcal{L}_{\mathrm{LM}} + 0.001\,\mathcal{L}_{\mathrm{KD}} + 5.0\,\mathcal{L}_f + 10^{-8}\,\mathcal{L}_{L2}$.
  - Minimal 3D-ViT report-free equivalent (same `2,000` unlabeled CT views, `500` steps, `0` reports):
    $$\mathcal{L} = \mathcal{L}_{\mathrm{aligncom}} + 5.0\,\mathcal{L}_f + 10^{-8}\,\mathcal{L}_{L2},$$
    where:
    - $\mathcal{L}_{\mathrm{aligncom}}$ is the unaltered `P0-1` output distillation loss (`aligncom._objective`: `fd_global + 0.50*kl_682 + 0.10*fd_local`), replacing $\mathcal{L}_{\mathrm{LM}} + \lambda_{\mathrm{KD}}\mathcal{L}_{\mathrm{KD}}$ (since a vision encoder has no next-token CE or vocab logits);
    - $\mathcal{L}_f = \frac{1}{17}\sum_{l=0}^{16} \mathrm{MSE}(h_l^{\mathrm{student}}, h_l^{\mathrm{teacher}})$ computed in FP32 across all `16` block outputs plus final `eva.norm` output using the frozen teacher on the **exact same training batch** (zero extra data; compute per-layer MSE incrementally to avoid stacking 16 full tensors in VRAM);
    - $\mathcal{L}_{L2} = \sum_{p \in \mathrm{attn.\{\sigma, \lambda\}}} \|p\|_2$ with `l2_weight = 1e-8` (exact `train.py:201-208`).

---

## 3. CPU Pre-Flight Checks (Before GPU Launch)

Run on CPU to catch structural bugs before spending GPU time:
1. **RetroRec Parameter & Forward Audit**: Assert `unique_storages == len(named_parameters)`, exact `encoder == 91,713,312 <= 96,670,080`, `prelude=[0,1]`, `core=[8..13]`, `coda=[14,15]` weights bit-equal to teacher, `adapter.weight.shape == (864, 1728)`, and `r=1` forward produces finite `(B, N, 864)` tokens with gradients flowing to `prelude`, `adapter`, `core`, `coda`.
2. **RetroRec Sampler & Curriculum Check**: Verify `1-sqrt` schedule over `500` steps yields `{1: 164, 2: 117, 3: 70, 4: 149}` and truncated BPTT records gradients only on the final `k <= s` passes.
3. **SharVeT Storage-Sharing & Budget Audit**: Verify every shared `Basis.weight` within a group shares a single underlying `data_ptr()` (counted once!), `unabsorbed_encoder <= 96,670,080`, `deployed_encoder <= 96,670,080`, trainable set contains **only** `sigma` and `identity_vector` (`224` tensors, all other `requires_grad == False`), and absorbing `sigma` into `Coefficient.weight` matches unabsorbed forward output to `< 1e-5` relative error.
4. **Activation Checkpointing Equivalence**: Verify per-block non-reentrant activation checkpointing matches eager forward & gradients on a synthetic `(1, 1, 32, 32, 32)` tensor for both baselines.

---

## 4. Deliverables & Target Artifacts

Save all checkpoints under `/data2/primus-baseline/loop-v2/com_loop_p01_2026/` (never `/`), and sync lightweight JSON receipts to `outputs/engineer/com-loop-p01-2026/`:
- `unit_tests_2026.json`
- `stage_a_2026_audit.json` (Step-0 `160³`/`192³` holdout cosines; SharVeT cluster assignments, per-group ranks, exact unabsorbed & absorbed param counts; RetroRec `(2,6,2)` param audit & `test_rec ∈ {1,2,4,8}` Step-0)
- `stage_b_2026_telemetry.json` (500-step logs, 25-step holdout monitor curves, `step500` endpoint SHA256s)
- `P0_1_2026_BASELINES_BENCHMARK.json` (full `CT-RATE 1,564` + `LP18_converged` + `LP18_legacy350` + `NoduleMNIST3D` 3-seed + paired `B=10,000` bootstrap CIs vs `Official_CRM` and `H_6x2_clean`; includes both `RetroRec_2x6x2_clean@r4` [official default] and `RetroRec_2x6x2_clean@r2` [iso-FLOP])
