<!-- ARIS workbench recovery: begin -->
## ARIS project recovery

At startup or after compact/restart, read the project recovery pointer [.aris/workbench/RECOVERY.md](.aris/workbench/RECOVERY.md) from the project root. Recover your current role, task, original owner and authorization from the original project instructions and current .aris/workbench/launch.json binding; do not infer a role from this shared entry. Then read that role's navigation, scope, current project state and required SKILL.md/resources before authorized action. LATEST_PREPARED.md locates preparation, not an active or delivered task. Compare it with the current owner and binding before using it. Preserve original goals, paused state, budgets, model/MCP routes, reviewer freshness and merge authorization.
<!-- ARIS workbench recovery: end -->

## Remote Compute Environment
- gpu: remote
- server_1: `A6000s` (2×RTX PRO 6000 96G), dir `/home/root123/ddw/primus-baseline`, data `/data2/primus-baseline`, python `/home/root123/ddw/primus-baseline/.conda/envs/primus/bin/python`
- server_2: `4090s` (4×RTX 4090 48G), dir `/data/ddw` (6.4 TB free, `uv` + Python 3.12 available)
- code_sync: rsync
- details: See [notes/SERVER.md](notes/SERVER.md) and remote `/home/root123/ddw/primus-baseline/AGENTS.md`. Reuse existing environments; keep weights/data on remote servers, sync only logs/metrics/reports to local `outputs/engineer/`.
