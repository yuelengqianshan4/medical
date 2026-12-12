"""A6000s Blackwell infrastructure entrypoint and frozen KiTS23 audit utilities."""
import argparse
import csv
import json
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

ROOT = Path("/home/root123/ddw/primus-baseline")
DROOT = Path("/data2/primus-baseline")
LOOP = DROOT / "loop-v2"
CACHE = LOOP / "cache"
BENCH = LOOP / "benchmarks"
HERE = Path(__file__).resolve().parent
DS = ROOT / "experiments/fold0-data/Dataset220_KiTS2023"
TRAINER_DIR = ROOT / "experiments/train-stats/baseline-s17/nnUNet_results/Dataset220_KiTS2023/COLIPRIPrimusTrainer__COLIPRIPlans__3d_fullres"
FOLD = TRAINER_DIR / "fold_0"
CKPT = FOLD / "checkpoint_final.safetensors"
FROZEN_SHA = "e0afe2974491bafc7d2dacdcd2d59a962c7afa62b2d8a1fadb848d3b9286f439"
REGIONS = ("kidney_and_masses", "masses", "tumor")
EPS_TOL = 1.1498198361434828


def setup_env():
    locations = {"TMPDIR": "tmp", "TORCHINDUCTOR_CACHE_DIR": "inductor", "TRITON_CACHE_DIR": "triton",
                 "CUDA_CACHE_PATH": "cuda", "XDG_CACHE_HOME": "xdg", "TORCH_EXTENSIONS_DIR": "torch_ext",
                 "TORCH_HOME": "torch", "HF_HOME": "hf", "MPLCONFIGDIR": "mpl", "NUMBA_CACHE_DIR": "numba"}
    for name, part in locations.items():
        path = CACHE / part
        path.mkdir(parents=True, exist_ok=True)
        os.environ[name] = str(path)
    os.environ["PRIMUS_DATA_ROOT"] = str(DROOT)
    for var in ("nnUNet_raw", "nnUNet_preprocessed", "nnUNet_results"):
        os.environ[var] = str(DROOT / var)
    os.environ["PRIMUS_CHECKPOINT_SPOOL"] = str(CACHE / "spool")
    (CACHE / "spool").mkdir(exist_ok=True)
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    os.environ.setdefault("CUDA_DEVICE_ORDER","PCI_BUS_ID")
    os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS","8")
    BENCH.mkdir(parents=True, exist_ok=True)
    tempfile.tempdir = str(CACHE / "tmp")
    sys.dont_write_bytecode = True
    return locations


def atomic_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w",encoding="utf-8",dir=path.parent,delete=False,suffix=".partial") as out:
        name = out.name
        json.dump(payload,out,indent=2,allow_nan=False,default=str)
        out.write("\n")
    os.replace(name,path)


def gpu_snapshot():
    fields=["index","uuid","utilization.gpu","memory.used","memory.free","memory.total","power.draw","temperature.gpu"]
    r=subprocess.run(["nvidia-smi","--query-gpu="+",".join(fields),"--format=csv,noheader,nounits"],
                     check=True,text=True,capture_output=True)
    records=[]
    for row in csv.reader(r.stdout.splitlines()):
        x=[v.strip() for v in row]
        rec={"index":int(x[0]),"uuid":x[1],"timestamp":time.time()}
        for k,val in zip(("utilization_percent","used_mib","free_mib","total_mib","power_w","temperature_c"),x[2:]):
            try: rec[k]=float(val)
            except ValueError: rec[k]=None
        records.append(rec)
    return records


def gpu_budget(device, fraction=0.90, enforce=True):
    import torch
    device=torch.device(device)
    if device.type!="cuda" or not .85<=fraction<=.92:
        raise ValueError("Select a CUDA device and 85–92 percent of its available memory")
    torch.cuda.set_device(device)
    free,total=torch.cuda.mem_get_info(device)
    allocated=torch.cuda.memory_allocated(device)
    # set_per_process_memory_fraction caps *all* cached allocator memory, including prior reservations.
    reserved=torch.cuda.memory_reserved(device)
    budget=int(fraction*int(free))
    limit=min(int(total),budget+reserved)
    if enforce:
        torch.cuda.set_per_process_memory_fraction(limit/total,device)
    props=torch.cuda.get_device_properties(device)
    return {"device":str(device),"device_uuid":str(props.uuid),"free_bytes":int(free),"total_bytes":int(total),
            "initial_allocated_bytes":int(allocated),"initial_reserved_bytes":int(reserved),"budget_bytes":budget,
            "allocator_limit_bytes":limit,"fraction":fraction,"enforced":enforce,
            "physical_samples":gpu_snapshot()}


def load_s17(device, prepared_state=None):
    import torch
    from nnunetv2.utilities.checkpoints import load_network_weights,read_checkpoint_metadata
    from nnunetv2.utilities.plans_handling.plans_handler import PlansManager
    if str(ROOT/"trainers") not in sys.path:
        sys.path.insert(0,str(ROOT/"trainers"))
    from colipri_trainer import COLIPRIPrimusTrainer
    freeze=json.loads((ROOT/"experiments/train-stats/provenance/freeze.json").read_text())
    f=next(v for v in freeze["train_only_seeds"] if v["seed"]==17)
    declared=f["checkpoint"]
    if Path(declared["path"]).resolve()!=CKPT.resolve() or declared["bytes"]!=CKPT.stat().st_size or declared["sha256"]!=FROZEN_SHA:
        raise ValueError("Frozen s17 checkpoint differs from the provenance record")
    m=read_checkpoint_metadata(str(CKPT))
    if m["current_epoch"]!=150 or m["fold"]!=0 or m["inference_allowed_mirroring_axes"]!=[0,1,2]:
        raise ValueError(f"Unexpected s17 metadata {m}")
    pm=PlansManager(str(TRAINER_DIR/"plans.json"))
    net=COLIPRIPrimusTrainer.build_network_architecture(pm,pm.get_configuration("3d_fullres"),1,3)
    state=load_network_weights(str(CKPT),"cpu") if prepared_state is None else prepared_state
    if prepared_state is not None and (not state or any(not isinstance(v,torch.Tensor) or v.device.type!="cpu" for v in state.values())):
        raise ValueError("A standby checkpoint must contain CPU weight tensors")
    net.load_state_dict(state,strict=True)
    del state
    return net.eval().to(torch.device(device))


@lru_cache(maxsize=1)
def _diameters():
    return {r["case_id"]:r["radiographic_size"] for r in json.loads((DROOT/"kits23/dataset/kits23.json").read_text())}


def _native_label(path):
    # nnUNet NibabelIOWithReorient reads in RAS, then reverses array axes.
    import nibabel as nib
    import numpy as np
    n=nib.as_closest_canonical(nib.load(str(path)))
    arr=np.asanyarray(n.dataobj)
    if arr.dtype!=np.uint8:
        arr=arr.astype(np.uint8,copy=False)
    return arr.transpose(2,1,0), tuple(float(v) for v in n.header.get_zooms()[:3][::-1]), n.affine


def _bounds(mask):
    import numpy as np
    nd=mask.ndim
    ends=[]
    for k in range(nd):
        axs=tuple(i for i in range(nd) if i!=k)
        idx=np.flatnonzero(mask.any(axis=axs))
        if idx.size==0:
            return None
        ends.append((max(0,int(idx[0])-1),min(mask.shape[k],int(idx[-1])+2)))
    return tuple(slice(a,b) for a,b in ends)


def _label_ratio(mask,labels):
    import numpy as np
    return (int(np.count_nonzero(mask & labels)),int(np.count_nonzero(mask)),int(np.count_nonzero(labels)))


@lru_cache(maxsize=1)
def _surface_impl():
    import fcntl
    import hashlib
    import tarfile
    src = ROOT / "experiments/train-stats/provenance"
    info = json.loads((src / "surface-distance.json").read_text())
    tar = src / info["archive"]
    if hashlib.sha256(tar.read_bytes()).hexdigest() != info["archive_sha256"]:
        raise ValueError("Frozen surface-distance archive mismatch")
    dest = CACHE / "metrics" / info["upstream_commit"]
    dest.mkdir(parents=True, exist_ok=True)
    with (dest / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with tarfile.open(tar, "r:gz") as archive:
            for name in ("__init__.py","metrics.py","lookup_tables.py"):
                key = "surface_distance/" + name
                path = dest / key
                expected = info["files"][key]["upstream_sha256"]
                if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == expected:
                    continue
                member = archive.getmember("surface-distance-" + info["upstream_commit"] + "/" + key)
                raw = archive.extractfile(member).read()
                if hashlib.sha256(raw).hexdigest() != expected:
                    raise ValueError(f"Frozen NSD module differs: {name}")
                path.parent.mkdir(exist_ok=True)
                tmp = path.with_suffix(".partial")
                tmp.write_bytes(raw)
                os.replace(tmp, path)
    if str(dest) not in sys.path:
        sys.path.insert(0,str(dest))
    from surface_distance import compute_surface_distances, compute_surface_dice_at_tolerance
    return compute_surface_distances, compute_surface_dice_at_tolerance


def native_case_metrics(case_id,prediction,properties):
    import numpy as np
    from scipy import ndimage
    compute_surface_distances,compute_surface_dice_at_tolerance=_surface_impl()
    ref,spacing,affine=_native_label(DROOT/"kits23/dataset"/case_id/"segmentation.nii.gz")
    pred=np.asarray(prediction)
    if pred.shape!=ref.shape:
        raise ValueError(f"{case_id} prediction {pred.shape} vs native reference {ref.shape}")
    if properties and "nibabel_stuff" in properties:
        actual=properties["nibabel_stuff"].get("reoriented_affine")
        if actual is not None and not np.allclose(actual,affine,atol=1e-4,rtol=0):
            raise ValueError(f"{case_id} reoriented native affine mismatch")
    if max(int(pred.max()),int(ref.max()))>3:
        raise ValueError(f"Unexpected KiTS label in {case_id}")
    bx=_bounds((pred>0)|(ref>0))
    if bx is None:
        bx=(slice(0,1),)*3
    pr=pred[bx]; gt=ref[bx]
    del ref,pred
    # Crop before the official surfel-area computation; only known-zero exterior is omitted.
    checks={}
    for name,select,tol in ((REGIONS[0],lambda y:y>0,1.0330772532390826),
                            (REGIONS[1],lambda y:y>=2,1.1328796488598762),
                            (REGIONS[2],lambda y:y==2,EPS_TOL)):
        a,b=select(pr),select(gt)
        tp,na,nb=_label_ratio(a,b)
        di=2*tp/(na+nb) if na+nb else 1.
        if not na or not nb:
            sd=1. if na==nb else 0.
        else:
            distances=compute_surface_distances(b,a,spacing)
            sd=float(compute_surface_dice_at_tolerance(distances,tolerance_mm=tol))
        checks[name]={"dice":di,"nsd":sd,"tp":tp,"pred":na,"gt":nb}
    tumor=gt==2
    pt=pr==2
    bxt=_bounds(tumor)
    if bxt is None:
        band_hits=band_n=zcc=ncc=0
    else:
        t=tumor[bxt]; p=pt[bxt]
        dist=ndimage.distance_transform_edt(np.pad(t,1),sampling=spacing)[1:-1,1:-1,1:-1]
        band=t & (dist>EPS_TOL) & (dist<=5.)
        band_hits=int(np.count_nonzero(p & band));band_n=int(np.count_nonzero(band))
        cc,ncc=ndimage.label(t,structure=np.ones((3,3,3),dtype=bool))
        overlaps=np.bincount(cc[p],minlength=ncc+1)
        zcc=int(np.count_nonzero(overlaps[1:]==0))
    cyst_tp,cyst_pred,cyst_gt=_label_ratio(pr==3,gt==3)
    t2c=int(np.count_nonzero(tumor & (pr==3)))
    diameter=_diameters().get(case_id)
    return {"case_id":case_id,"regions":checks,"mean_fg_dice":float(np.mean([v["dice"] for v in checks.values()])),
            "mean_nsd":float(np.mean([v["nsd"] for v in checks.values()])),"spacing_mm":spacing,
            "diameter_cm":diameter,"cyst_gt":cyst_gt,"cyst_dice":(2*cyst_tp/(cyst_pred+cyst_gt) if cyst_pred+cyst_gt else None),
            "tumor_to_cyst_voxels":t2c,"tumor_gt_voxels":checks["tumor"]["gt"],
            "boundary_hits":band_hits,"boundary_target":band_n,
            "tumor_components":int(ncc),"zero_overlap_tumor_components":zcc,
            "tumor_positive_zero_overlap_case":bool(checks["tumor"]["gt"] and checks["tumor"]["tp"]==0)}


def aggregate_case_metrics(rows_by_case):
    import numpy as np
    xs=list(rows_by_case.values())
    if not xs: return {"cases":0}
    def avg(values):
        keep=[v for v in values if v is not None]
        return float(np.mean(keep)) if keep else None
    def ratio(a,b):return a/b if b else None
    def group(rows):
        return {"n":len(rows),"mean_fg_dice":avg([v["mean_fg_dice"] for v in rows]),
                "tumor_dice":avg([v["regions"]["tumor"]["dice"] for v in rows]),
                "cyst_dice":avg([v["cyst_dice"] for v in rows]),"mean_nsd":avg([v["mean_nsd"] for v in rows])}
    out={"cases":len(xs),"mean_fg_dice":avg([v["mean_fg_dice"] for v in xs]),
         "mean_nsd":avg([v["mean_nsd"] for v in xs]),
         "regions":{r:{metric:avg([v["regions"][r][metric] for v in xs]) for metric in ("dice","nsd")} for r in REGIONS},
         "boundary_hits":sum(v["boundary_hits"] for v in xs),"boundary_target":sum(v["boundary_target"] for v in xs),
         "small_tumor":group([v for v in xs if v["diameter_cm"] is not None and float(v["diameter_cm"])<=4]),
         "cyst_positive":group([v for v in xs if v["cyst_gt"]>0]),
         "zero_overlap_tumor_components":sum(v["zero_overlap_tumor_components"] for v in xs),
         "tumor_components":sum(v["tumor_components"] for v in xs),
         "zero_overlap_tumor_cases":sum(v["tumor_positive_zero_overlap_case"] for v in xs)}
    out["boundary_recall"]=ratio(out["boundary_hits"],out["boundary_target"])
    r=rows_by_case.get("case_00417")
    out["case_00417"]={"tumor_to_cyst_voxels":r["tumor_to_cyst_voxels"],"tumor_gt":r["tumor_gt_voxels"],
                       "tumor_to_cyst_fraction":ratio(r["tumor_to_cyst_voxels"],r["tumor_gt_voxels"])} if r else None
    return out


def official_metrics(workers):
    import hashlib
    with CKPT.open("rb") as checkpoint:
        if hashlib.file_digest(checkpoint,"sha256").hexdigest()!=FROZEN_SHA:
            raise ValueError("Frozen checkpoint failed SHA-256")
    cases=sorted(json.loads((DS/"splits_final.json").read_text())[0]["val"])
    if len(cases)!=98:raise ValueError("Frozen fold 0 must have 98 cases")
    out=BENCH/"official_s17.json"
    old=json.loads(out.read_text()) if out.exists() else {}
    if old.get("status")=="complete":
        return
    def one(case):
        seg,_,_=_native_label(FOLD/"validation"/f"{case}.nii.gz")
        return case,native_case_metrics(case,seg,{})
    t=time.monotonic()
    rows={}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for case,row in pool.map(one,cases):
            rows[case]=row
            if len(rows)%10==0:print("official cases",len(rows),flush=True)
    results=aggregate_case_metrics(rows)
    src=json.loads((FOLD/"validation/dice.json").read_text())
    same=abs(results["mean_fg_dice"]-src["regions"]["mean_foreground_dice"])<1e-9
    nsd_ref=next(v["mean_surface_dice"] for v in json.loads((ROOT/"experiments/train-stats/provenance/freeze.json").read_text())["train_only_seeds"] if v["seed"]==17)
    same=same and abs(results["mean_nsd"]-nsd_ref)<1e-7
    record={"status":"complete" if same else "discrepancy","source":"frozen s17 native predictions",
            "sha256":FROZEN_SHA,"score_wall_seconds":time.monotonic()-t,"reference_mean_nsd":nsd_ref,
            "reference_mean_fg_dice":src["regions"]["mean_foreground_dice"],
            "aggregate":results,"cases":rows}
    atomic_json(out,record)
    if not same:raise ValueError("Native re-score and official KiTS anchors differ")



class UnsupportedNativeRestore(ValueError):
    """The serialized nnUNet plan is outside the audited linear region exporter."""


def native_restore_geometry(plans_manager, configuration_manager, label_manager, properties):
    import numpy as np
    from nnunetv2.preprocessing.resampling.default_resampling import determine_do_sep_z_and_axis
    conf = configuration_manager.configuration
    kwargs = conf.get('resampling_fn_probabilities_kwargs', {})
    if (conf.get('resampling_fn_probabilities') != 'resample_data_or_seg_to_shape' or kwargs.get('is_seg') is not False
            or kwargs.get('order') != 1 or kwargs.get('order_z') != 0 or not label_manager.has_regions
            or tuple(label_manager.regions_class_order) != (1, 3, 2)):
        raise UnsupportedNativeRestore(f'Unsupported resampler, interpolation or region plan: {kwargs}')
    supported = {'is_seg','order','order_z','force_separate_z','separate_z_anisotropy_threshold'}
    if set(kwargs)-supported:
        raise UnsupportedNativeRestore(f'Unknown resampling options: {set(kwargs)-supported}')
    forward = tuple(int(i) for i in plans_manager.transpose_forward)
    backward = tuple(int(i) for i in plans_manager.transpose_backward)
    source_spacing = tuple(float(v) for v in configuration_manager.spacing)
    if len(source_spacing) != 3 or sorted(forward) != [0,1,2] or tuple(np.argsort(forward)) != backward:
        raise UnsupportedNativeRestore('Only the 3D inverse-transpose convention is supported')
    target_spacing = tuple(float(properties['spacing'][i]) for i in forward)
    flags = {k:kwargs[k] for k in ('separate_z_anisotropy_threshold',) if k in kwargs}
    separate, axis = determine_do_sep_z_and_axis(kwargs.get('force_separate_z'), source_spacing, target_spacing, **flags)
    if separate:
        ax = np.asarray(axis).reshape(-1)
        if len(ax) != 1 or int(ax[0]) not in (0,1,2):
            raise UnsupportedNativeRestore(f'Unexpected separate-axis interpolation request: {axis}')
        axis = int(ax[0])
    else:
        axis = None
    target = tuple(int(n) for n in properties['shape_after_cropping_and_before_resampling'])
    whole = tuple(int(n) for n in properties['shape_before_cropping'])
    bbox = tuple((int(lo),int(hi)) for lo,hi in properties['bbox_used_for_cropping'])
    if (len(target)!=3 or len(whole)!=3 or len(bbox)!=3 or any(n<=0 for n in target) or
            any(not 0 <= lo < hi <= n for (lo,hi),n in zip(bbox,whole)) or tuple(hi-lo for lo,hi in bbox)!=target):
        raise UnsupportedNativeRestore('Native uncropping geometry is inconsistent')
    return {'current_spacing':source_spacing,'new_spacing':target_spacing,'separate_axis':axis,
            'target_shape':target,'shape_before_crop':whole,'bbox':bbox,'transpose_backward':backward,
            'regions_class_order':(1,3,2)}


def _native_coordinates(n_in, n_out, nearest, device):
    import torch
    # Match skimage/ndimage.zoom(grid_mode=True) and the installed explicit
    # separated-axis np.floor(coords + .5), including exact half-grid ties.
    if n_in == n_out:
        return [(torch.arange(n_out,device=device),None)]
    coord = torch.arange(n_out,device=device,dtype=torch.float64).add_(0.5).mul_(n_in/n_out).sub_(0.5)
    if nearest:
        return [(coord.add_(0.5).floor_().clamp_(0,n_in-1).long(),None)]
    coord.clamp_(0.,n_in-1.)
    lo = coord.floor().long(); hi = (lo+1).clamp_(max=n_in-1)
    frac = coord-lo
    return [(lo,1.-frac),(hi,frac)]


def _native_score_slab(score, choices, region_shape):
    import itertools
    import torch
    # SciPy's order-1 tensor-product interpolation accumulates in double.
    # Only a target slab and one corner are resident in FP64 at any point.
    result = torch.zeros(region_shape,device=score.device,dtype=torch.float64)
    for (iz,wz),(iy,wy),(ix,wx) in itertools.product(*choices):
        term = score[iz[:,None,None],iy[None,:,None],ix[None,None,:]].double()
        if wz is not None:
            term.mul_(wz[:,None,None])
        if wy is not None:
            term.mul_(wy[None,:,None])
        if wx is not None:
            term.mul_(wx[None,None,:])
        result.add_(term)
    # skimage promotes np.float16 to float32 before ndimage.zoom writes its
    # output. nnUNet casts the resized score back to the original logits dtype.
    if score.dtype != torch.float64:
        result = result.float()
    return result.to(score.dtype)


def restore_native_gpu(logits, plans_manager, configuration_manager, label_manager, properties, *, slab_depth=16,
                       fallback=False, max_slab_voxels=2**22):
    """Restore [3,Z,Y,X] native-order region logits to native canonical uint8 labels on CUDA.

    No device synchronization or full-volume probability buffer is required. The
    optional CPU fallback is reserved for unrecognized nnUNet plans or dtypes.
    """
    import torch
    if not isinstance(logits,torch.Tensor) or logits.device.type != 'cuda':
        raise ValueError('restore_native_gpu expects an existing CUDA logits tensor')
    if slab_depth < 1 or max_slab_voxels < 1:
        raise ValueError('Slab bounds must be positive')
    try:
        if logits.ndim != 4 or logits.shape[0] != 3 or logits.dtype not in (torch.float16,torch.float32,torch.float64):
            raise UnsupportedNativeRestore(f'Unsupported logits: {logits.dtype}, {tuple(logits.shape)}')
        geo = native_restore_geometry(plans_manager,configuration_manager,label_manager,properties)
    except UnsupportedNativeRestore:
        if not fallback:
            raise
        from nnunetv2.inference.export_prediction import convert_predicted_logits_to_segmentation_with_correct_shape as official
        out = official(logits.detach().cpu(),plans_manager,configuration_manager,label_manager,properties,
                       return_probabilities=False,num_threads_torch=2)
        out = torch.as_tensor(out)
        if out.numel() and (out.min() < 0 or out.max() > 255):
            raise UnsupportedNativeRestore('Official output labels exceed the uint8 return contract')
        return out.to(device=logits.device,dtype=torch.uint8).contiguous()
    target = geo['target_shape']; source = tuple(logits.shape[1:]); sep = geo['separate_axis']
    depth = min(slab_depth, max(1, max_slab_voxels//(target[1]*target[2])))
    with torch.inference_mode(), torch.autocast(device_type='cuda', enabled=False):
        result = torch.zeros(geo['shape_before_crop'],device=logits.device,dtype=torch.uint8)
        cropped = result[tuple(slice(lo,hi) for lo,hi in geo['bbox'])]
        coords = [_native_coordinates(i,o,k==sep,logits.device) for k,(i,o) in enumerate(zip(source,target))] if source!=target else None
        for low in range(0,target[0],depth):
            high = min(low+depth,target[0]); out = cropped[low:high]
            if coords is not None:
                rows = [(idx[low:high], None if w is None else w[low:high]) for idx,w in coords[0]]
                choices = [rows,coords[1],coords[2]]
            for channel,label in enumerate(geo['regions_class_order']):
                score = (logits[channel,low:high] if coords is None else
                         _native_score_slab(logits[channel], choices, (high-low,target[1],target[2])))
                # LabelManager.apply_inference_nonlin first promotes to FP32.
                # Strict > .5 is important for scores in the FP32 sigmoid rounding interval.
                out.masked_fill_(torch.sigmoid(score.float()) > 0.5,label)
        return result.permute(geo['transpose_backward']).contiguous()


def choose_native_restore_calibration_cases(data_dir, cases, plans_manager, configuration_manager, label_manager, limit=4):
    """Pick small real cases from each interpolation mode before adding larger tests."""
    import pickle
    import math
    from pathlib import Path
    if not 1 <= limit <= 4:
        raise ValueError('Use between one and four paired calibration cases')
    groups = {}
    for case in sorted(cases):
        with (Path(data_dir)/(case+'.pkl')).open('rb') as f:
            props = pickle.load(f)
        geo = native_restore_geometry(plans_manager,configuration_manager,label_manager,props)
        key = 'ordinary_trilinear' if geo['separate_axis'] is None else f'separate_axis_{geo["separate_axis"]}'
        row = {'case':case,'mode':key,'native_volume_voxels':math.prod(geo['shape_before_crop']),
               'original_spacing':list(geo['new_spacing']),'target_shape':list(geo['target_shape'])}
        groups.setdefault(key,[]).append(row)
    for rows in groups.values():
        rows.sort(key=lambda row:(row['native_volume_voxels'],row['case']))
    selected=[]
    while len(selected)<limit and any(groups.values()):
        for mode in sorted(groups):
            if groups[mode] and len(selected)<limit:
                selected.append(groups[mode].pop(0))
    return selected


def compare_native_restore(logits, plans_manager, configuration_manager, label_manager, properties, *,
                           case=None, slab_depth=16, num_threads_torch=2, gpu_labels=None):
    """Run the installed official CPU converter on the exact same logits and report integer parity."""
    import numpy as np
    import torch
    import time
    from nnunetv2.inference.export_prediction import convert_predicted_logits_to_segmentation_with_correct_shape as official
    if gpu_labels is None:
        start=torch.cuda.Event(enable_timing=True); end=torch.cuda.Event(enable_timing=True)
        start.record(torch.cuda.current_stream(logits.device))
        gpu_labels=restore_native_gpu(logits,plans_manager,configuration_manager,label_manager,properties,slab_depth=slab_depth)
        end.record(torch.cuda.current_stream(logits.device)); end.synchronize()
        gpu_seconds=start.elapsed_time(end)/1000.
    else:
        gpu_seconds=None
    host=logits.detach().cpu(); t0=time.perf_counter()
    cpu=official(host,plans_manager,configuration_manager,label_manager,properties,return_probabilities=False,num_threads_torch=num_threads_torch)
    cpu_seconds=time.perf_counter()-t0; cpu=np.asarray(cpu); gpu=gpu_labels.cpu().numpy()
    if cpu.shape!=gpu.shape:
        raise RuntimeError(f'Native shape mismatch: {cpu.shape} vs {gpu.shape}')
    confusion=np.zeros((4,4),dtype=np.int64)
    for i in range(0,len(cpu),slab_depth):
        ci=cpu[i:i+slab_depth]; gi=gpu[i:i+slab_depth]
        if ci.max()>3 or gi.max()>3:
            raise ValueError('Unexpected KiTS23 label number')
        counts=np.bincount((ci.astype(np.uint8)*4+gi).ravel(),minlength=16).reshape(4,4)
        confusion+=counts
    dice={}
    for name,ids in {'kidney_and_masses':(1,2,3),'masses':(2,3),'tumor':(2,),'cyst':(3,)}.items():
        rows=list(ids); den=int(confusion[rows,:].sum()+confusion[:,rows].sum())
        dice[name]=float(2*confusion[np.ix_(rows,rows)].sum()/den) if den else None
    diff=int(confusion.sum()-np.trace(confusion))
    return {'case':case,'geometry':native_restore_geometry(plans_manager,configuration_manager,label_manager,properties),
            'original_logit_shape':list(logits.shape),'logit_dtype':str(logits.dtype),'total_voxels':int(cpu.size),
            'voxel_disagreements':diff,'identical_labels':diff==0,'region_dice_gpu_vs_official_restore':dice,
            'confusion_rows_cpu_columns_gpu':confusion.tolist(),'gpu_restore_seconds':gpu_seconds,
            'official_cpu_restore_seconds':cpu_seconds,'reference_threads':num_threads_torch}


def collect_benchmarks():
    import hashlib
    names=("data_stage","data_stage_verify","data_loader","official_s17","val_gpu0_smoke","val_batch_sweep_gpu1",
           "fast_1view_gpu1","fast_1view_dual","batched_8view","batched_8view_gpu1",
           "val_batch_sweep_gpu0","val_batch_sweep_gpu0_fp16","batched_8view_fp16_idle","gpu0_availability","gpu0_batch_check","restore_paired","restore_paired_final","batched_8view_bf16","fast_1view_warm","fast_1view_standby","official_workload","stage0_gpu_timing")
    paths={name:BENCH/(name+".json") for name in names}
    for phase in ("sdpa","compile","sweep","probe","dual","ddp","online","fp8","summary"):
        paths["blackwell_"+phase]=BENCH/"blackwell"/phase/"latest.json"
    bundle={"timestamp_unix":time.time(),"checkpoint":str(CKPT),"checkpoint_sha256":FROZEN_SHA,"measurements":{}}
    for name,path in paths.items():
        if not path.is_file():
            continue
        raw=path.read_bytes()
        data=json.loads(raw)
        bundle["measurements"][name]={"remote":str(path),"sha256":hashlib.sha256(raw).hexdigest(),"result":data}
    bundle["programs"]={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in HERE.glob("*.py")}
    atomic_json(BENCH/"infra_benchmark.json",bundle)
    print("Collected",list(bundle["measurements"]),flush=True)


def sync_to_workspace(destination):
    folder=Path(destination).expanduser().resolve()
    folder.mkdir(parents=True, exist_ok=True)
    # The source is a fixed aggregate of metrics and program hashes. Never transfer images or weights.
    subprocess.run(["rsync","-a","-e","ssh -T -o BatchMode=yes -o ClearAllForwardings=yes",
                    "A6000s:"+str(BENCH/"infra_benchmark.json"),str(folder/"infra_benchmark.json")],check=True)


def main():
    delegates = {"stage": "data_stage.py", "compute": "blackwell_opt.py", "validate": "fast_val.py"}
    if sys.argv[1:2] and sys.argv[1] in delegates:
        setup_env()
        program = HERE / delegates[sys.argv[1]]
        os.execv(sys.executable, [sys.executable, "-B", "-u", str(program), *sys.argv[2:]])
        return
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("status","official","stage","compute","validate","collect","sync"))
    parser.add_argument("--workers",type=int,default=6)
    parser.add_argument("--destination",default="outputs/engineer")
    args=parser.parse_args()
    if args.action=="sync":
        sync_to_workspace(args.destination)
        return
    setup_env()
    if args.action=="status":
        print(json.dumps({"gpus":gpu_snapshot(),"cache":str(CACHE),"frozen_checkpoint":str(CKPT)},indent=2))
    elif args.action=="collect":
        collect_benchmarks()
    elif args.action=="official":
        official_metrics(args.workers)



if __name__=="__main__":
    main()

