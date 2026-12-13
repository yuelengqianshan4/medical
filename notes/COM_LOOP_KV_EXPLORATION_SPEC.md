# `CoM-Loop` KV-Level Exploration & Innovation Spec (Open-Ended, Empirical-First)

> **User Mandate (`2026-12-13 02:12 PST`)**:
> 基于现有 `CoM-Loop` 架构，结合最新 Loop Transformer 的 KV 相关研究，进一步探索 **KV 层面的优化与创新**，拔高论文上限。
> - **先分析**现有模型的跨轮次 KV 冗余、表征变化与真实计算/显存瓶颈；
> - **再自主提出、互相挑刺、验证并迭代**有潜力的方法；
> - **不预设技术路线**，兼顾 **方法创新性（顶会故事一致性）**、**模型性能（多模态 + 3D 分类/分割）** 与 **实际计算效率（真实墙钟延迟与激活显存）**；
> - **双角色协同**：`engineer`（`w1:p2`, **`GPT-6.3-Astra max`**）与 `writer`（`w1:p3`, **`Gemini 4 Carbon · high`**）平等提出 idea、互相严苛挑刺、跑小实验快速证伪与迭代。

---

## 1. Strict Scientific, Hardware & Scope Guardrails

1. **Zero Interference with Active Production Queues**:
   - **NEVER touch** `A6000s GPU 1` (`KiTS23_H_6x2_clean_NoMem_150ep`, Queue 2), `4090s GPU 3` (`Lung_S0 → Lung_F_6x2 → Queue 3`), `4090s GPUs 0/1/2` (strictly forbidden), or `3090 GPUs 0 & 1` (`Hepatic_H_4x3 ‖ NoMem`, Queue 1).
   - **Compute Target**: Check `A6000s GPU 0` (`RTX PRO 6000 96GB`) via `nvidia-smi` first. Run KV diagnostics & micro-experiments ONLY on an idle/exclusive GPU (`A6000s GPU 0` if free, or `A6000s GPU 1` only after Queue 2 completes and exits). Record `device_uuid`, `other_compute_pids`, and exact wall-clock/VRAM telemetry in every JSON.
2. **Strict Zero-Overlap & Output Isolation**:
   - **NEVER overwrite** anything in `outputs/engineer/com-loop-clean/` or remote `/data2/primus-baseline/loop-v2/com_loop_clean/`.
   - All remote KV experiments live under `/data2/primus-baseline/loop-v2/com_loop_kv/`; sync JSON receipts locally to `outputs/engineer/com-loop-kv/`.
   - Use ONLY the zero-overlap `com_loop_clean` cohorts (`682` Fold-0 train patients; `24` monitoring patients for fast diagnostics; full `1,564`-vol `CT-RATE` & `NoduleMNIST3D` / Fold-0 benchmarks only for clean evaluation, never for tuning/leakage).
3. **Exclusive Write Scopes**:
   - `writer` (`w1:p3`, `Gemini 4 Carbon · high`) writes ONLY to `.aris/workbench/outputs/writer/`.
   - `engineer` (`w1:p2`, `GPT-6.3-Astra max`) writes ONLY to `.aris/workbench/outputs/engineer/` (plus remote `/data2/primus-baseline/loop-v2/com_loop_kv/` synced to `outputs/engineer/com-loop-kv/`).
   - `main` (`w1:p1`) coordinates rounds, verifies receipts, updates `notes/`, and approves escalation from micro-experiments to full runs.

---

## 2. Multi-Round Open-Ended Debate & Micro-Experiment Protocol

### Round 1 (Parallel: Literature + First-Principles Analysis ‖ Real 3D KV Forensics)

#### Track 1A — `writer` (`Gemini 4 Carbon · high`) → `.aris/workbench/outputs/writer/KV_LOOP_R1_LIT_AND_IDEAS.md`
1. **Up-to-Date Literature Survey (2024–2026, Web-Verified)**:
   - Looped / Recursive Transformer KV mechanisms: e.g., **Mixture-of-Recursions (MoR)** KV sharing/caching, **Ouro / LoopLM**, **Relaxed Recursive Transformers (Bae et al.)**, **Huginn / Recurrent Depth**, **Cross-Layer Attention (CLA)**, **YOCO**, **MiniCache**, **ResFormer / Value Residual Learning (Zhou et al.)**, **Multi-Head Latent Attention (MLA)**, **Attention / KV Reuse in ViTs, Video & Diffusion Transformers**.
2. **First-Principles Analysis of Bidirectional 3D `CoM-Loop` vs. Autoregressive LLMs**:
   - Critically dissect the structural difference: in single-pass 3D CT encoding (`192³ → 13,824` tokens, `160³ → 8,000` tokens, 3D RoPE, bidirectional full attention), there is **no autoregressive token-by-token decoding KV cache**.
   - Identify where KV actually creates **real leverage** in `CoM-Loop` (`2 + 6×2 + 2` and `2 + 4×3 + 2`):
     - Compute & activation-VRAM leverage ($O(N^2)$ SDPA/FlashAttention over `8k–13.8k` 3D tokens, backward-pass saved activations, `K/V` projection & adapter overhead);
     - Representational leverage (bridging the `−1.40 / −1.85 pp` `CT-RATE R@10` gap, `−0.49 pp` `KiTS23` gap, `case_00417` / `lung_059` fine-structure sensitivity, or eliminating `Memory` via principled KV-level recurrence);
     - Theoretical unification with `CoM-Fold` (we already discovered `Q/K` is far more compressible than `FC2` — why, and what does that imply for cross-visit `K/V` geometry & attention?).
3. **Propose 2–3 Distinct, Concrete Candidate Ideas (Zero Preconception)** + **5 Sharp Empirical Questions** for `engineer` to test.

#### Track 1B — `engineer` (`GPT-6.3-Astra max`) → `.aris/workbench/outputs/engineer/KV_LOOP_R1_DIAGNOSTICS_AND_IDEAS.md` + `outputs/engineer/com-loop-kv/kv_diagnostics_r1.json`
1. **Real 3D Compute & Activation-VRAM Breakdown (`Official_CRM`, `H_6x2_clean`, `H_4x3_clean`)**:
   - Profile on `192³` (`13,824` tokens, inference BF16/FP16) and `160³` (`8,000` tokens, inference + training fwd/bwd): exact ms, % wall-clock, FLOPs, and peak VRAM for `Q/K/V proj`, `3D RoPE`, `SDPA / FlashAttention`, `Attn O-proj`, `MLP (FC1g/FC1x/FC2)`, and `B(Ax)` adapters!
   - Explicitly expose whether the `4.5%–7.3%` slowdown of `CoM-Loop` comes from `B(Ax)` kernel launches, `QKV`, `SDPA`, or `MLP`, AND measure the theoretical + practical wall-clock ceiling of any KV/attention-level skip, share, compression, or reuse!
2. **Cross-Visit K, V, Q & Attention-Map Forensics (`24` Zero-Overlap Monitoring CTs, `192³` & `160³`)**:
   - Across Visit 1 vs. Visit 2 in `H_6x2_clean` (`blocks[2..7]` vs `blocks[8..13]`), Visits `1 → 2 → 3` in `H_4x3_clean`, AND matched layer pairs in `Official_CRM`:
     - Per-block & per-head cosine similarity and relative drift $\|X^{(m+1)} - X^{(m)}\|_F / \|X^{(m)}\|_F$ for **pre-RoPE `K`**, **post-RoPE `K`**, **`V`**, **`Q`**, and **attention output**;
     - Effective rank / singular-value spectrum of $K^{(m)}$, $V^{(m)}$, $\Delta K$, $\Delta V$ (across tokens & channels);
     - Sampled attention-map similarity across visits: Jensen-Shannon / KL divergence, cosine similarity of attention rows, and top-$k$ attended token overlap!
     - Inspect per-head heterogeneity (do some heads have near-identical attention maps / KV across visits while others change sharply?).
3. **Zero-Training Counterfactual KV Perturbation Probes (Fast, `≤ 3 min`)**:
   - Measure `AttentionPool1D` cosine, dense token cosine, AND real inference latency/VRAM on the `24` monitoring volumes when applying clean probes to `H_6x2_clean` / `H_4x3_clean`:
     - (a) Share/reuse Visit-1 $K$ (or subset of blocks/heads) in Visit 2;
     - (b) Share/reuse Visit-1 $V$;
     - (c) Share/reuse both $(K, V)$;
     - (d) Reuse Visit-1 attention map / logits $A^{(1)}$ with Visit-2 $V^{(2)}$ (or hybrid head-selective reuse);
     - (e) Cross-visit KV fusion / Value-residual ($V^{(2)} \leftarrow (1-\alpha)V^{(2)} + \alpha V^{(1)}$ or Visit-2 $Q$ attending to cross-visit KV);
     - (f) Low-rank / latent KV compression (MLA/GQA-style) across visits.
4. **Independently Propose 2–3 Data-Driven KV Ideas** grounded directly in the measured diagnostics (exact equations, predicted accuracy vs. latency/VRAM trade-off, and failure modes).

---

### Round 2 (Parallel Mutual Critique & Stress-Testing — "互相挑刺")
- **`writer`** reads `engineer`'s R1 report & JSON → writes `.aris/workbench/outputs/writer/KV_LOOP_R2_CRITIQUE_AND_SYNTHESIS.md`:
  - Ruthlessly critiques `engineer`'s ideas (novelty vs. MoR/CLA/ResFormer/Ouro, top-venue reviewer objections, story fit with `CoM-Fold`).
  - Explicitly kills or revises any of `writer`'s own R1 ideas contradicted by `engineer`'s empirical diagnostics.
- **`engineer`** reads `writer`'s R1 report → writes `.aris/workbench/outputs/engineer/KV_LOOP_R2_CRITIQUE_AND_PILOT_PLAN.md`:
  - Ruthlessly critiques `writer`'s ideas (CUDA/FlashAttention kernel reality, memory-bandwidth vs. FLOP traps, gradient/RoPE stability, exact measurable speedup/VRAM math).
  - Converges on **Top 2–3 surviving candidate ideas** with a concrete, fair, fast **Pilot 1 micro-experiment design (`≤ 30–45 min` total)** testing accuracy (`24`-case cosine + full `CT-RATE` `ZS18`/`R@10` + `NoduleMNIST3D` or fast 3D seg probe) AND real exclusive-GPU wall-clock ms / VRAM!

### Round 3 (Micro-Experiments → Post-Pilot Critique & Iteration)
- `engineer` executes Pilot 1 on an exclusive idle GPU (`outputs/engineer/com-loop-kv/pilot1_*.json`), reporting unvarnished wins and failures.
- `writer` and `engineer` jointly diagnose Pilot 1 results and iterate (Pilot 2 / architecture refinement) until we either (a) lock a genuinely superior, top-venue-worthy KV innovation integrated cleanly with `CoM-Loop`, or (b) prove empirically why a direction fails and pivot cleanly.
