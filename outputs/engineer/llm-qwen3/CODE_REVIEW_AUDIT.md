# Qwen3-4B CoM-Fold independent code review

**PASS for the local implementation and CPU checks. All four findings are resolved. No P0 or P1 remains.** All 29 offline tests passed. The H2 interval requires at least two paired packs, restart telemetry survives a completed step-2 stop and resume, the BF16 norm probe isolates the rounding difference, and paired task inference rejects conflicting revisions.

The review covers all 16 files (2,687 lines) under [experiments/llm-qwen3](../../../experiments/llm-qwen3), including both test suites, the package initializer, README and dependency pins. References are the [locked 1B/2A/3A/4A plan](../../../.aris/workbench/outputs/llm_qwen3_plan/QWEN3_4B_COMFOLD_VS_CONCERTINA_PLAN.md), [Concertina e81aaada](../../../.aris/workbench/outputs/llm_qwen3_plan/concertina_official.py) and [the two-visit solver](../../../experiments/loop-v2/com_loop/fold.py). Module line numbers refer to the reviewed files under `qwen3_comfold/`. The verdict covers source inspection and the offline CPU evidence below. The 1B/2A pilot and further 3A/4A approvals remain separate decisions.

## Findings and regression evidence

### P1 · Resolved — one-pack intervals and H2 eligibility

`eval_dist.py:50–70` merges repeated pack IDs and removes empty packs. If all 64 dev windows share one ID, each of 10,000 bootstrap draws would select exactly the same pack. A KL of 0.30 versus 0.40 with equal NLL would yield an interval of approximately [−0.10, −0.10], enough to satisfy `trainer.py:36–45` without independent replication.

`stats.py:13–32,47–85` requires at least two uniquely paired, nonempty packs with matching target counts for distributional comparisons and the four-arm KL interaction. Both paths report `n_packs`. Point estimates remain available from `evaluate`. `tests/test_protocol_cpu.py:116–139` rejects a single 65,536-target pack on both inference paths. Its two-pack case checks unequal token counts, reversed pack order, KL, NLL and exponentiated NLL. `tests/test_protocol_cpu.py:46–67` verifies H2’s strict upper endpoint, NLL condition and separate approval requirement.

### P2 · Resolved — save and reload telemetry across a restart

`trainer.py:369–388` records save and reload measurements after serializing the binary checkpoint. Rebuilding the log solely from that checkpoint would discard those measurements at the resume boundary. Lines 310–330 retrieve the complete matching row from the prior log, compare the update and recorded duration, and restore its memory samples before rewriting history. Subsequent rows outside the resumed history are excluded.

`tests/test_protocol_cpu.py:78–113` compares three uninterrupted updates with a stop at update 2 followed by a restart. The test inserts simulated save and reload records in the log after the binary snapshot. Both appear exactly once in the restored row. Every deployed parameter matches the uninterrupted run exactly and the rebuilt model passes the tied schema check.

### P2 · Resolved — isolated BF16 norm drift

`modeling.py:19–32,143–149` multiplies by the scale in FP32 before casting. The pinned Transformers 4.57.3 `models/qwen3/modeling_qwen3.py:59–64` casts before multiplication. End-to-end split drift combines many effects. `modeling.py:232–261` isolates the scale ordering by passing the same teacher activations to each corresponding BF16 student norm, checking equal scales, selecting the correct local visit and restoring the prior visit index.

`tests/test_protocol_cpu.py:290–309` covers four norm types on four logical layers in a shifted B3 fixture, including both paired visits and two dense singletons. The maximum absolute difference was **0.015625** and the maximum relative L2 difference was **0.0031040383**. The shared final norm had zero maximum absolute difference. The separate BF16 logit drifts in `tests/test_acceptance_cpu.py:158–179` were 0.005368697 for J-S vs J-B and 0.004925367 for J-G vs J-BG.

### P2 · Resolved — pairing ordinal IDs across dataset revisions

`eval_lmeval.py:53–64,73–80,167–174` returns positional document IDs and separate revision metadata. Two reordered revisions of the same size can have identical ordinal IDs. `stats.py:88–100,134–149` rejects conflicting revision maps before item pairing, including through the full Base-7 Holm path. `tests/test_protocol_cpu.py:141–152` uses equal ordinal IDs with mismatched revisions and checks rejection. The same fixture verifies the exact McNemar p-value and equal task weighting for compatible inputs.

## Verified implementation

| Area | Evidence |
|---|---|
| Architecture and tied weights | `topology.py:50–94,106–187` verifies names, shapes, trainability and identity. `modeling.py:131–162` retains one token table. `trainer.py:72–96,106–128,284–301` restores the tie before enumerating unique parameters, accumulates once and refreshes in place. The two gradient contributions share one parameter, accumulator and master. `tests/test_acceptance_cpu.py:84–117,196–230` covers all 26 planned meta layouts and both optimizer modes. A-G and J-G each have 2,273,787,896 scalars in 1,028 tensors. |
| Gates, replay and KV | `modeling.py:35–115,210–229` omits zero-rank A.0/B.0, retains two logits, applies FP32 softmax and uses every stored gated branch on each visit. The bound pair resets `_Step` and `layer_idx` before each call, including recomputation. This matches `concertina_official.py:72–114,131–140`. `tests/test_acceptance_cpu.py:46–81,120–147,233–306` checks both native visits, all gradients, shifted replay, all 36 unexpanded KV slots through L+1 including 35, suffix causality and the split fixed window (2,3). |
| Moments, initializer and rank spending | `moments.py:11–58` gathers Q/O/Gate/Down pre-hook Grams with autocast off, highest FP32 precision and one trace ridge. `convert.py:19–82` groups solves by space. `solver.py:10–62,75–168` matches `fold.py:7–14,36–43,65–93`, including negative even components, the joint core and reciprocal balancing. Native subtraction precedes FP32 SVD. `solver.py:171–230` implements bounded rank reachability. `tests/test_protocol_cpu.py:19–43,191–228` verifies the 66,060,288-scalar allocation, local penalties and writeback probes. |
| Loss, update and limits | `distill_loss.py:7–48` matches `concertina_official.py:209–226`. Tile means are weighted before differentiation and one backward reaches the student. `trainer.py:16–66,113–149,179–227,331–368` implements the single shift, FP32 accumulation, one average and clip, AdamW with `foreach=False`, resident or slab transfers, 16/256 and 128/2,048 schedules, and conditional pauses. Track B uses a strict 20% threshold and B4 on ties. Tests cover B=1,2,4 in FP32/BF16, restart weights and simulated admission. |
| Scoring and inference | `eval_dist.py:25–70,73–124` computes masked token sums and separates fixed-window, native-group and trajectory errors. `eval_lmeval.py:21–80,96–174` keeps the reconstructed model, rechecks count, and sets explicit zero-shot likelihood choices for MMLU, Redux, Pro and eligible BBH tasks. Redux uses the pinned OK subset. Four free-response BBH tasks are separated. `stats.py:47–160` recomputes exponentiated NLL in paired pack draws and swaps, uses exact two-sided McNemar, stratifies macro accuracy and retains all 18 Holm slots with p=1 for omissions. |
| Systems | `modeling.py:61–69` forms temporary D0 weights on active static visits. `profile_systems.py:10–37,52–87,90–166` checks parity and slots, times last-position prefill and 128 cached calls from fresh prefixes, excludes decode setup and reports peaks and cache growth. `tests/test_acceptance_cpu.py:309–331` exercises the small CPU path. The 1,760-token value is an arithmetic threshold. |

## CPU evidence and limits

The offline run from `experiments/llm-qwen3` used Python 3.11 in `/tmp/qwen3-comfold-local-4b`, CUDA hidden, single-threaded BLAS and pytest cache disabled. `python -B -m pytest -q -s -p no:cacheprovider` exited 0 with **29 passed, 1 warning in 14.48 s**. The warning concerns future PEFT compatibility with the pinned Transformers version.

Pack IDs must represent independent groups. The pack count alone cannot establish that documents or boundary context are disjoint. H2 takes a caller-supplied interval. The revision check can compare only recorded metadata when callers pin the task revisions. If the complete log row is unavailable, checkpoint history alone cannot reconstruct post-save telemetry.

The 4B checks used meta tensors. CPU tests used small random models and synthetic data. Device admission was simulated. The likelihood test used one synthetic request, and the override test checked configuration and keys. Real benchmark coverage, device placement, memory headroom and throughput remain unmeasured. No GPU, MPS, network, remote setup, weights or datasets were used for this review. No execution or budget extension is authorized by this report.
