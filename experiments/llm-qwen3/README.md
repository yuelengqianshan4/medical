# Qwen3 adjacent-pair folding

The reference is Qwen3-4B with 36 logical visits and tied token weights. A-G and J-G have the same 2,273,787,896 unique scalars and 1,028 tensors. The comparison changes the initializer while keeping both gate logits, all norms, and the trainable layout fixed.

## Local acceptance

Run from this directory with Python 3.11 and the dependencies in `pyproject.toml` (including `test` and `eval`). Tests use synthetic token IDs and the [pinned Concertina source](../../.aris/workbench/outputs/llm_qwen3_plan/concertina_official.py) at revision `e81aaada`. The [4B configuration](../../.aris/workbench/outputs/llm_qwen3_plan/qwen3_4b_config.json) is used for shape-only checks. Neither weights nor datasets are needed.

```sh
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 python -m pytest -q
```

## Conversion and reload

`collect_moments` takes unpadded **inputs**. Training and distributional scoring take **whole windows** of 1,025 IDs. Split and decontaminate documents before packing according to [§6.1](../../.aris/workbench/outputs/llm_qwen3_plan/QWEN3_4B_COMFOLD_VS_CONCERTINA_PLAN.md). Keep each document and its boundary context in one evaluation pack. Use seed 17 and the same ordered training windows across arms.

```python
from qwen3_comfold.convert import convert
from qwen3_comfold.modeling import build_student
from qwen3_comfold.moments import collect_moments
from qwen3_comfold.topology import FoldSpec, make_spec, verify_schema

# teacher is the tied, frozen, BF16 Qwen3ForCausalLM using native SDPA.
grams = collect_moments(teacher, calibration[:, :-1].split(1), expected_rows=262_144)
teacher.cpu()
student, audit = convert(teacher, make_spec("J-G"), grams, checkpoint_pairs=True)
```

The collection pass needs only the teacher backbone. Release the student before building the next arm. Use the CPU conversion pass for the spectral solves. For J-WF the allocated rank map is in `student.fold_spec`. `build_student` constructs the module layout with empty corrections for loading saved weights. Use `convert` for a fresh fold.

```python
import torch

state = torch.load("endpoint.pt", map_location="cpu", weights_only=True, mmap=True)
spec = FoldSpec.from_dict(state["spec"])
model = build_student(teacher, spec)
model.load_state_dict(state["state_dict"], strict=True)
verify_schema(model, spec, dtype=torch.bfloat16)
model.eval()
```

## Run boundaries

- `trainer.train` consumes a single arm, an ordered tensor, a stream ID and a development callback. Use one output directory per arm and stage. Resume via that run's `restart.pt`. Use a fresh conversion for each new stage.
- Under 1B/2A the pilot consists of A-G and J-G only. The optimizer uses FP32 masters. Stage 1 has 256 updates and 16,384 targets per update. Pair replay requires cache-free forwards. Serialize forwards because the local visit index is shared during each call.
- Under 3A/4A, `h2_decision` and `track_b_decision` determine eligibility. Further runs require separate approval. Keep selection C4 separate from reporting C4.
- `eval_dist.evaluate` records per-pack sums for paired inference. Pass the same pack IDs to both arms. `eval_dist.diagnostics` uses teacher inputs to each of the 18 fixed windows. `stats.step0_family` reserves all 18 hypothesis slots and assigns omitted comparisons p = 1.
- All measured speed and memory claims require separate device admission and a hardware run. CPU schema and numerical checks establish neither throughput nor memory headroom.
