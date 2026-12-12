## Remote Compute Environment
- gpu: remote
- server_1: `A6000s` (2×RTX PRO 6000 96G), dir `/home/root123/ddw/primus-baseline`, data `/data2/primus-baseline`, python `/home/root123/ddw/primus-baseline/.conda/envs/primus/bin/python`
- server_2: `4090s` (4×RTX 4090 48G), dir `/data/ddw` (6.4 TB free, `uv` + Python 3.12 available)
- code_sync: rsync
- details: See [notes/SERVER.md](notes/SERVER.md) and remote `/home/root123/ddw/primus-baseline/AGENTS.md`. Reuse existing environments; keep weights/data on remote servers, sync only logs/metrics/reports to local `outputs/engineer/`.
