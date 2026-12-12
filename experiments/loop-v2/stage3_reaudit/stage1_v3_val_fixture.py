"""Export the locked, evaluation-only Task06 val26 image tiles independently of training."""
from collections import Counter
import os
from pathlib import Path
import tempfile

import numpy as np

from stage1_v3_data import BASE, OUT, atomic, digest, local_patients, pause_io, read

PROMPTS = ["Lung tumor.", "No lung tumor.", "Lung nodule.", "No lung nodule.",
           "Lung cancer.", "No lung cancer."]


def export():
    from reaudit_runtime import bootstrap
    bootstrap()
    from transfer_data import patch
    from transfer_text import embeddings
    import torch
    torch.set_num_threads(3)
    folder = OUT / "validation"
    folder.mkdir(exist_ok=True, parents=True)
    source = BASE / "stage3-clean/Wave2/vlm.json"
    cohort = read(source)["thorax"]
    val = {r["patient_id"] for r in local_patients() if r["task"] == "lung" and r["split"] == "val"}
    if set(cohort["val"]) != val or len(val) != 13:
        raise RuntimeError("Validation patient IDs differ from the locked Task06 fold")
    rows = [r for r in cohort["pairs"] if r["case"] in val]
    counts = Counter((r["case"], r["label"]) for r in rows)
    if counts != Counter((case, label) for case in val for label in (0, 1)):
        raise RuntimeError("Each validation patient must have both locked image tiles")
    result = {"status":"complete", "sampling":"fixed held-out Wave2 Task06 val26",
              "locked_receipt_sha256":digest(source), "prompts":PROMPTS,
              "rows":[{"patient_id":r["case"],"label":r["label"]} for r in rows]}
    for filename in ("val26.npy", "prompts.npy"):
        with tempfile.NamedTemporaryFile(dir=folder, delete=False, suffix=".partial") as f:
            temp = Path(f.name)
            if filename == "val26.npy":
                tiles = np.lib.format.open_memmap(temp, mode="w+", dtype=np.float16, shape=(26,1,192,192,192))
                for i, row in enumerate(rows):
                    pause_io()
                    ct = np.load(BASE/"stage3-clean/Wave2/Task06_RAS_2mm_v1"/row["case"]/"ct.npy",
                                 mmap_mode="r", allow_pickle=False)
                    tile = patch(ct, row["start"], 192, -1)
                    if not np.isfinite(tile).all() or tile.min() < -1 or tile.max() > 1:
                        raise ValueError("Held-out image is outside the expected CT range")
                    tiles[i,0] = tile
                tiles.flush()
                del tiles
            else:
                vectors, _ = embeddings(PROMPTS)
                if vectors.shape != (6,768):
                    raise ValueError(f"Unexpected frozen prompt shape: {vectors.shape}")
                np.save(f, vectors, allow_pickle=False)
        path = folder/filename
        os.replace(temp, path)
        result[filename] = {"path":str(path), "sha256":digest(path)}
    atomic(folder/"manifest.json", result)
    print("Held-out evaluation fixture complete", flush=True)


if __name__ == "__main__":
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("Export the held-out evaluation fixture on CPU with CUDA hidden")
    export()
