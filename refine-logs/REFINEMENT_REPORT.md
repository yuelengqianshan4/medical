# `CoM-Loop` Multi-Round Cross-Model Refinement Report

## Score Trajectory (`01a26b24-dad9-78d3-bb5a-88a9a8e94e2e`, `gpt-6-astra xhigh`)
- **Round 1 (`6.65 / 10`)**: Identified over-claiming around early `CoM-Loop` framing, missing exact parameter/byte accounting, and need for second-backbone verification.
- **Round 2 (`7.65 / 10`)**: Elevated problem fidelity (`9/10`) and contribution structure (`7/10`); required exact equal-parameter 2D/3D second-backbone verification (`D2-v2`) and full `150ep` native-grid 3D segmentation.
- **Round 3 (`7.53 / 10`)**: Accepted `D2-v2` (`Method Specificity 8.5`, `Contribution Quality 8.0`), and critically caught cross-stage split mismatch (`10/13` `Lung` and `45/61` `Hepatic` unlabeled val overlap between `stage1_v3` `seed=17` and `nnU-Net` Fold-0 `seed=12345`). Triggered complete zero-overlap `com_loop_clean` regeneration across all 3 GPU servers.
- **Round 4 (`8.40 / 10`)**: Accepted `25/25` zero-overlap repair, `3,590`-file byte audit, clean `CT-RATE` & 3-seed `NoduleMNIST3D` benchmarks, `D2-v2` narrowings, and same-host `Lung` readout deletion design; required code-exact alignment/schedule/attribution documentation and completion of clean `150ep` 8-view 3D segmentation benchmarks.
- **Round 5 (`8.85 / 10`)**: Accepted all 7/7 completed zero-overlap benchmarks (`Lung`, `HepaticVessel`, `KiTS23`, `CT-RATE`, `NoduleMNIST3D`), genuine end-to-end Memory-free Stage-E1 control (`H_6x2_NoMem_StageB_clean`), and all Round-4 specification fixes (`Problem Fidelity 9`, `Method Specificity 9`, `Contribution Quality 9`, `Frontier Leverage 8`, `Feasibility 9.5`, `Validation Focus 9`, `Venue Readiness 8`). Declared **all primary experimental blockers resolved** and identified 3 surgical manuscript-level documentation/wording fixes (all applied in [FINAL_PROPOSAL.md](FINAL_PROPOSAL.md)).

## Key Artifacts
- Final zero-discrepancy proposal: [refine-logs/FINAL_PROPOSAL.md](FINAL_PROPOSAL.md)
- Round-5 independent review: [refine-logs/com_loop_round_5_codex_review.md](com_loop_round_5_codex_review.md)
- Deterministic evidence check (`45/45` literal-value presence verified): [.aris/evidence_precheck.json](../.aris/evidence_precheck.json)
- Raw clean JSON benchmarks: `outputs/engineer/com-loop-clean/{CTRATE_COM_LOOP_CLEAN_BENCHMARK.json, STAGE_D1_CLEAN_NODULE_BENCHMARK.json, A6000s/LUNG_150EP_CLEAN_NATIVE_BENCHMARK.json, 4090s/LUNG_H4X3_150EP_CLEAN_NATIVE_BENCHMARK.json, 3090/HEPATIC_150EP_CLEAN_NATIVE_BENCHMARK.json, A6000s/KITS23_150EP_CLEAN_COM_LOOP_BENCHMARK.json, 4090s-ext/STAGE_E1_CLEAN_ATTRIBUTION_CONTROLS.json}` and `outputs/engineer/com-loop-staged/STAGE_D_SECOND_BACKBONE_FAIR_V2.json`.
