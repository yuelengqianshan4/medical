# Round 2 Independent Method Review

- **Reviewer**: Same fresh-context independent reviewer thread (`9346e6f9-5cc5-42b5-a2ea-3d896f8d6939`)
- **Review Independence**: `same-family` (`acceptance_status: provisional`)
- **Overall Score**: **8.00 / 10** (↑ from 5.85)
- **Verdict**: **REVISE** (2 surgical mechanism/loss fixes away from READY)

## Parsed Scores

| Dimension | Weight | R1 | R2 |
|---|---:|---:|---:|
| Problem Fidelity | 15% | 7 | **9** |
| Method Specificity | 25% | 4 | **7** |
| Contribution Quality | 25% | 6 | **8** |
| Frontier Leverage | 15% | 7 | **8** |
| Feasibility | 10% | 6 | **9** |
| Validation Focus | 5% | 7 | **8** |
| Venue Readiness | 5% | 6 | **8** |
| **Overall** | **100%** | 5.85 | **8.00** |

## Remaining Action Items
1. **[CRITICAL] Bug A — Prefix-Consistent Stage-I Supervision on `h_6`**: Supervise cycle `k` strictly against `T_{5 + 4(k-1)}` (`Cycle1 → T5`, `Cycle2 → T9`, `Cycle3 → T13`), eliminating target conflict on deterministic prefix `h_6` across `r ∈ {1,2,3}`.
2. **[CRITICAL] Bug B — 2-Output Pre-Coda Gate `(g_fg, g_hard)`**: Replace 1-output `has_fg` gate (which inverts easy-kidney vs small-tumor routing) with `Linear(864 → 2)` (`1,730` params): `g_fg` trained on `1[any fg]` for Tier-0 background skip, and `g_hard` trained with dataset-agnostic online self-supervision `1[L_seg_win(L8) > δ]` for Tier-2 `L16` continuation. Include 2-tier (`τ_deep=0`) ablation in E2.
3. **[MINOR] Shared-Prefix Single-Pass `h_6` in E2**: Compute `h_6` once per batch in E2 and branch to `L8` and `L16` (`r_eff = 3`, ~25% faster E2 training).
