"""Extend the verified seed-17 FineWeb stream without changing any pilot inputs."""
import os
import sys
import time

from study_runtime import ROOT, DATA, OUT, check_cpu, disk, load, now, put
from overnight_worker import DATA2


def prepare():
    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
    assert check_cpu() == 29
    disk()
    sys.path.insert(0,str(ROOT / "cpu_checks"))
    import prepare_data as p
    import numpy as np

    start = time.monotonic()
    assert DATA2 != DATA and not (DATA2 / "summary.json").exists()
    DATA2.mkdir(parents=True,exist_ok=True)
    p.OUT = DATA2
    p.status("initializing")
    ref = load(DATA / "summary.json")
    assert ref["seed"] == p.SEED == 17 and p.L == 1024
    for source in ref["source_files"]:
        assert source == p.FILES[source["path"]]
        p.require(source["path"])
    assert p.matches("fineweb-edu",["10BT"]) == ref["fineweb_order"]
    tk = p.AutoTokenizer.from_pretrained(ROOT / "model", local_files_only=True, use_fast=True)
    assert tk.eos_token_id == ref["eos"]
    ex = p.Exclusions()
    assert p.benchmarks(ex) == ref["base7"]
    assert load(DATA2/"base7_item_ids.json") == load(DATA/"base7_item_ids.json")
    s = p.Splits(tk,ex)
    fw, val = p.fineweb(), p.c4()
    s.take(fw,"dev",64)
    s.take(fw,"fineweb_report",64)
    s.take(val,"c4_selection",64)
    s.take(val,"c4_report",64)
    s.take(p.wikitext(),"wikitext2_test")
    s.take(fw,"calibration",256,holdout=False,independent=False)
    assert len(ex.long)==ref["unique_spans"] and dict(ex.sources)==ref["decontamination_inputs"]
    for name in s.saved:
        assert np.array_equal(np.load(DATA2/(name+".npy")),np.load(DATA/(name+".npy")))
        assert load(DATA2/(name+"_packs.json")) == load(DATA/(name+"_packs.json"))
    p.status("heldout_and_calibration_match",spans=len(ex.long))
    disk()
    s.take(fw,"train",32768,holdout=False,independent=False)
    p.dump("exclusions.json",s.excluded)
    train = np.load(DATA2/"train.npy",mmap_mode="r")
    assert train.shape == (32768,1025)
    assert np.array_equal(train[:4096],np.load(DATA/"train.npy"))
    checks = p.independent_rescan(s)
    checks.update(stage1_prefix_windows=4096,heldout_and_calibration_match=True)
    assert checks["residual_matches"] == 0 and checks["disjoint_document_ids"]
    details = dict(ref)
    details.update(stage="2",utc=now(),elapsed_s=time.monotonic()-start,
                   source_files=[p.FILES[f] for f in sorted(p.USED)],verification=checks,
                   split_stats=s.stats,unchecked="Extended benchmark suite outside the paired Base-7 run")
    p.dump("summary.json",details)
    put(OUT/"receipts/STAGE2_DATA.json",state="passed",seed=17,split_stats=s.stats,
        training_windows=len(train),targets=len(train)*1024,verification=checks,
        order=ref["ordering"],task_counts=ref["base7"],heldout_spans=len(ex.long),
        stream=DATA2.name+"/"+details["utc"],seconds=details["elapsed_s"],disk_free_gib=disk())
    p.status("passed",verification=checks)


if __name__=="__main__":
    prepare()
