# Score Evolution (`CoM-Loop`: Post-Hoc Closed-Form Folding of 3D Medical Foundation Models)

| Round | Problem Fidelity (15%) | Method Specificity (25%) | Contribution Quality (25%) | Frontier Leverage (15%) | Feasibility (10%) | Validation Focus (5%) | Venue Readiness (5%) | Overall | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 (`01a26b24`, `gpt-6-astra xhigh`) | 8 | 7 | 5 | 8 | 8 | 5 | 4 | **6.65** | REVISE |
| 2 (`01a26b24`, `gpt-6-astra xhigh`) | 9 | 8 | 7 | 8 | 8 | 6 | 5 | **7.65** | REVISE |
| 3 (`01a26b24`, `gpt-6-astra xhigh`) | 8 | 8.5 | 8 | 8 | 7 | 3 | 3 | **7.53** | REVISE *(caught `folddata.py` vs `native_prepare.py` `Lung/Hepatic` split mismatch; method & D2-v2 jumped to `8.5/8.0`)* |
| 4 (`01a26b24`, `gpt-6-astra xhigh`) | 9 | 8.5 | 8.5 | 8 | 9 | 8 | 6 | **8.40** | REVISE *(accepted 25/25 zero-overlap `com_loop_clean` split fix, clean `CT-RATE` & 3-seed `Nodule`, D2 narrowings, & 3-server launches; flagged `aligncom.py` focal/LR math docs, `F/MemOFF` attribution wording, & pending clean `150ep` seg completion)* |
| 5 (`01a26b24`, `gpt-6-astra xhigh`) | **9** | **9** | **9** | **8** | **9.5** | **9** | **8** | **8.85** | **FINAL (`MAX_ROUNDS=5`, all experimental blockers resolved; 3 surgical prose/code-doc fixes applied directly in `FINAL_PROPOSAL.md`)** |

---

<details>
<summary>Archived Historical Run (2026-12-10: Earlier Layer-Dropped `Elastic-Loop` Proposal — Superseded by `CoM-Loop`)</summary>

| Round | Problem Fidelity | Method Specificity | Contribution Quality | Frontier Leverage | Feasibility | Validation Focus | Venue Readiness | Overall | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 7 | 4 | 6 | 7 | 6 | 7 | 6 | **5.85** | REVISE |
| 2 | 9 | 7 | 8 | 8 | 9 | 8 | 8 | **8.00** | REVISE |
| 3 | 9 | 9 | 9 | 9 | 9 | 9 | 9 | **9.00** | **READY** |

</details>
