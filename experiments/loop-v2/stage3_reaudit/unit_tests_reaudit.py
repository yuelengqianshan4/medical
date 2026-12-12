"""Verify actual train/calibration/held-out KiTS grid metadata on CPU before any GPU inference."""
from pathlib import Path
import hashlib
import json
import os
import sys

ROOT=Path("/data2/primus-baseline/loop-v2/stage3-reaudit")
LOOP=Path("/home/root123/ddw/primus-baseline/experiments/loop-v2")
for sub in ("stage3_iter2","stage3_clean","stage2","stage1","infra",""):
    sys.path.append(str(LOOP/sub))


def main():
    if os.environ.get("CUDA_VISIBLE_DEVICES")!="":
        raise RuntimeError("Preflight requires CUDA_VISIBLE_DEVICES empty")
    from voronoi_150ep import Grid,voronoi_axis_partition,window_targets
    from gate_fit_iter2 import gate_data
    from iter2_runtime import atomic_json,utc
    import blosc2
    import fast_val as fv
    import numpy as np
    import torch
    torch.set_num_threads(2)
    expected=[((0,80),0,240,((0,120),(120,240))),((0,42,85),0,245,((0,101),(101,144),(144,245))),
              ((0,),24,136,((24,136),)),((0,81),0,241,((0,121),(121,241)))]
    fixtures={}
    for (starts,lo,hi,parts),name,probe in zip(expected,("outer_shell_240","case_00435_axis","padded_single_axis","integer_tie"),(16,143,120,120)):
        result=voronoi_axis_partition(starts,lo,hi)
        assert result==parts
        owners=[i for i,(a,b) in enumerate(result) if a<=probe<b]
        physical=[i for i,s in enumerate(starts) if s<=probe<s+160]
        assert len(owners)==1 and owners[0] in physical
        if name in ("outer_shell_240","padded_single_axis"):assert owners==physical==[0]
        if name=="integer_tie":assert owners==[0] and physical==[0,1]
        fixtures[name]=dict(starts=starts,padded_valid=[lo,hi],half_open_intervals=result,query_x=probe,
                            owner=owners[0],physical_windows=physical,multiplicity=len(physical),
                            rule="Exact midpoint ties belong to the earlier physical window")
    shuffled=Grid.build([(80,0,0),(0,0,0)],(240,160,160),(slice(None),)*3)
    assert shuffled.boxes[1][0]==(0,120) and shuffled.keep([0.,0.],.5).tolist()==[True,True]
    labels=np.zeros((240,160,160),dtype=np.int8)
    labels[16,10,6]=2; labels[200,67,21]=1
    gt=window_targets(labels,shuffled)
    assert gt["voronoi_fg"].tolist()==[1,1] and gt["voronoi_mass"].tolist()==[0,1]
    data,split=gate_data(fv)
    receipt={"status":"running","source":"Live CT and label b2nd metadata and original fast_val.pad_and_steps(cpu)",
             "seed":17,"split":split,"tests":fixtures,"cases":{},"started_at":utc()}
    seen=set()
    for group,cases in split.items():
        assert not (set(cases)&seen)
        seen.update(cases)
        for case in cases:
            ct=blosc2.open(str(data/(case+".b2nd")),mode="r")
            seg=blosc2.open(str(data/(case+"_seg.b2nd")),mode="r")
            shape=tuple(map(int,ct.shape))
            assert shape==tuple(seg.shape) and shape[0]==1
            virtual=torch.zeros((),dtype=torch.uint8).expand(shape)
            padded,coords,revert=fv.pad_and_steps(virtual,torch.device("cpu"))
            grid=Grid.build(coords,padded.shape[1:],revert)
            result=grid.audit_geometry()
            assert all(result[k]==0 for k in ("zero_owner","multi_owner","out_of_window_owner","uncovered_voxels")),case
            receipt["cases"][case]=dict(split=group,input_shape=shape,padded=list(padded.shape[1:]),
                                         valid=grid.valid,axes=grid.axes,**result)
            del padded,ct,seg
    groups={name:sum(receipt["cases"][c]["windows"] for c in cases) for name,cases in split.items()}
    assert len(seen)==194 and groups=={"gate_train":6172,"gate_calibration":2868,"validation":9949},groups
    assert receipt["cases"]["case_00435"]["axes"][0]==(0,42,85)
    receipt["tests"]["case_00435_axis"]["actual_case_match"]=True
    receipt["tests"]["case_00435_axis"]["actual_axes"]=receipt["cases"]["case_00435"]["axes"]
    totals={k:sum(r[k] for r in receipt["cases"].values()) for k in
            ("valid_voxels","zero_owner","multi_owner","out_of_window_owner","uncovered_voxels","oracle_voxels","protected_windows","windows")}
    receipt.update(status="complete",finished_at=utc(),totals=totals,group_windows=groups,
                   coordinate_rule="Integer midpoint ties go to the earlier physical window; 3D multiplicity is the exact Cartesian product",
                   hash_split=hashlib.sha256(json.dumps(split,sort_keys=True).encode()).hexdigest(),
                   geometry_sha256=hashlib.sha256(Path(__file__).with_name("voronoi_150ep.py").read_bytes()).hexdigest(),
                   unit_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    atomic_json(ROOT/"unit_tests_reaudit.json",receipt)
    print(json.dumps(dict(status="complete",cases=len(seen),group_windows=groups,totals=totals)),flush=True)


if __name__=="__main__":
    main()
