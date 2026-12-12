"""A6000s GPU leases, dependency checks and wall-clock supervision for Waves 1–2."""
from dataclasses import dataclass
from datetime import datetime, timezone
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import uuid

CODE = Path("/home/root123/ddw/primus-baseline/experiments/loop-v2/stage3_clean")
DATA = Path("/data2/primus-baseline/loop-v2")
ROOT = DATA / "stage3-clean"
LOCKS = DATA / "locks"
FLAG = LOCKS / "PAUSE_IO"
STATE = ROOT / "queue_status.json"
PYTHON = CODE.parents[2] / ".conda/envs/primus/bin/python"
POLL = 5
GOOD = ("complete", "completed")
ENDED = (*GOOD, "failed", "skipped", "blocked", "timed_out")


@dataclass(frozen=True)
class Job:
    name: str
    cap: int
    phases: tuple
    needs: tuple = ()
    gpu0: bool = False
    exclusive: bool = False
    lung_data: bool = False
    conditional: bool = False


def phase(script, args, receipt, checkpoint=None):
    return ((script, *args), receipt, checkpoint)


def path_jobs(arm, key, bridges):
    extra = ("--bridges",) if bridges else ()
    return [
        Job(key+"_align", 4800, (phase("train_clean.py", ("align", *extra),
            arm+"/align.json", arm+"/aligned.safetensors"),), ("clean_benchmark",) if bridges else (),
            conditional=bridges),
        Job(key+"_train", 5400, (phase("train_clean.py", ("train", *extra),
            arm+"/train.json", arm+"/checkpoint_final.pt"),), (key+"_align",), conditional=bridges),
        Job(key+"_benchmark", 4800, (phase("bench_clean.py", ("benchmark", *extra),
            arm+"/eval.json"),), (key+"_train",), exclusive=True, conditional=bridges),
    ]


clean = path_jobs("E2_Clean", "clean", False)
bridge = path_jobs("E2_BridgedPrefix", "bridged", True)
arm_b = Job("arm_b", 5400, (
    phase("train_clean.py", ("arm_b_train",), "Arm_B/train.json", "Arm_B/checkpoint_final.pt"),
    phase("bench_clean.py", ("arm_b_eval",), "Arm_B/eval.json")), gpu0=True)
vlm = Job("vlm", 2400, (phase("transfer_jobs.py", ("vlm",), "Wave2/vlm.json"),),
          ("clean_train", "arm_b"), lung_data=True)
lungs = [Job("lung_"+arm, 3600, (phase("transfer_jobs.py", ("lung", "--arm", arm),
              "Wave2/Lung_"+arm+".json", "Wave2/Lung_"+arm+"/checkpoint_final.pt"),),
             ("clean_align",) if arm=="E2" else (), gpu0=True, lung_data=True) for arm in ("S0","S2a","E2")]
JOBS = {j.name:j for j in (clean[0], clean[1], arm_b, clean[2], *bridge, vlm, *lungs)}


def utc():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(path.read_text()) if path.is_file() else {}


def atomic(path, data):
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2)+"\n")
    os.replace(tmp, path)


def run_env(gpu):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONDONTWRITEBYTECODE="1",
               OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="2", PYTHONUNBUFFERED="1",
               PRIMUS_DATA_ROOT="/data2/primus-baseline")
    for key, directory in {"TMPDIR":"tmp", "XDG_CACHE_HOME":"cache", "TRITON_CACHE_DIR":"triton",
                           "TORCHINDUCTOR_CACHE_DIR":"inductor", "HF_HOME":"hf", "CUDA_CACHE_PATH":"cuda",
                           "MPLCONFIGDIR":"mpl", "NUMBA_CACHE_DIR":"numba", "TORCH_HOME":"torch",
                           "TORCH_EXTENSIONS_DIR":"torch_ext"}.items():
        path = ROOT / "runtime" / directory
        path.mkdir(parents=True, exist_ok=True)
        env[key] = str(path)
    return env


def gpus():
    out = subprocess.check_output(["nvidia-smi","--query-gpu=index,memory.used,utilization.gpu",
                                   "--format=csv,noheader,nounits"], text=True, timeout=8)
    return {str(i):{"used_mib":m,"util_pct":u} for i,m,u in
            (map(int, row.split(",")) for row in out.splitlines())}


def admissible(gpu, sample):
    return sample["used_mib"] < (2000 if gpu == 0 else 2500) and (gpu != 0 or sample["util_pct"] == 0)


def try_lock(path):
    fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o660)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(fd)
        return None
    return fd


def stamp(pid):
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")",1)[1].split()
        return fields[19] if fields[0] != "Z" else None
    except (FileNotFoundError, ProcessLookupError):
        return None


def phase_ok(ph):
    _, receipt, checkpoint = ph
    record = read(ROOT / receipt)
    return record.get("status") in GOOD and (checkpoint is None or
            ((ROOT / checkpoint).is_file() and (ROOT / checkpoint).stat().st_size > 0))


def verified_tests():
    res = read(ROOT / "unit_tests.json")
    if res.get("status") != "passed" or res.get("device") != "cpu" or len(res["tests"]) != 5:
        raise RuntimeError("Missing five real CPU tests")
    if not all(item.get("passed") is True for item in res["tests"].values()):
        raise RuntimeError("CPU test failed")
    for name, value in res["source_sha256"].items():
        if hashlib.sha256((CODE / name).read_bytes()).hexdigest() != value:
            raise RuntimeError(f"CPU verification predates a change to {name}")
    for job in JOBS.values():
        for argv, _, _ in job.phases:
            if not (CODE / argv[0]).is_file():
                raise FileNotFoundError(CODE / argv[0])
    return res["verified_utc"]


def lung_ready():
    dataset = DATA/"datasets/Task06_Lung"
    stage = read(DATA/"datasets/download_status.json").get("stage","")
    if not (dataset/"dataset.json").is_file() or stage in ("downloading_Task06_Lung","extracting_Task06_Lung"):
        return False
    pairs = read(dataset/"dataset.json")["training"]
    return bool(pairs) and all((dataset/row[key]).is_file() and (dataset/row[key]).stat().st_size > 0
                               for row in pairs for key in ("image","label"))


def verify_idle(gpu):
    procs = subprocess.check_output(["nvidia-smi","-i",str(gpu),"--query-compute-apps=pid",
                                     "--format=csv,noheader,nounits"], text=True, timeout=8)
    snap = gpus()[str(gpu)]
    if procs.strip() or not admissible(gpu, snap) or snap["util_pct"] != 0:
        raise RuntimeError(f"Benchmark GPU {gpu} not exclusive at admission: {snap}, {procs.strip()}")


def quiet_io(deadline):
    # The downloader checks PAUSE_IO between chunks. Existing tar/assembly may
    # finish naturally before calibration begins; do not signal the downloader.
    stable = None
    while time.monotonic() < deadline:
        procs = subprocess.check_output(["ps","-eo","comm=,args="], text=True)
        extracting = any(s.lstrip().startswith("tar ") and ("Task06_Lung" in s or "Task08_HepaticVessel" in s)
                         for s in procs.splitlines())
        sizes = []
        for p in (DATA/"datasets").glob("**/*"):
            if p.name.startswith("part_") or p.name.endswith(".assembling"):
                try:
                    sizes.append((str(p), p.stat().st_size))
                except OSError:
                    pass
        signature = sorted(sizes)
        if not extracting and signature == stable:
            return
        stable = signature
        time.sleep(3)
    raise TimeoutError("Dataset I/O did not quiesce before benchmark cap")


def stop_child(proc):
    if proc.poll() is not None:
        return
    os.killpg(proc.pid, signal.SIGTERM)
    try:
        proc.wait(timeout=4)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()


def worker(job, gpu, token, allowance, lease_fd):
    def stopped(sig, frame):
        raise InterruptedError(f"worker received signal {sig}")
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, stopped)
    deadline = time.monotonic()+allowance
    owned = False
    proc = None
    log = ROOT/"logs"/f"{job.name}_{token}.log"
    res = {"job":job.name,"gpu":gpu,"token":token,"started_utc":utc(),"pid":os.getpid(),"log":str(log)}
    try:
        if job.exclusive:
            verify_idle(gpu)
            with FLAG.open("x") as f:
                owned = True
                f.write(token+"\n")
            quiet_io(deadline)
            verify_idle(gpu)
        with log.open("ab",buffering=0) as output:
            for ph in job.phases:
                if phase_ok(ph):
                    continue
                argv, receipt, _ = ph
                command = [str(PYTHON),"-B","-u",str(CODE/argv[0]),*argv[1:]]
                output.write((utc()+" "+str(command)+"\n").encode())
                proc = subprocess.Popen(command, cwd=CODE, env=run_env(gpu), stdout=output, stderr=subprocess.STDOUT,
                                        start_new_session=True, pass_fds=(lease_fd,))
                try:
                    rc = proc.wait(timeout=max(.01,deadline-time.monotonic()))
                except subprocess.TimeoutExpired as err:
                    raise TimeoutError(f"Exceeded {job.name} wall cap") from err
                if rc or not phase_ok(ph):
                    raise RuntimeError(f"Phase {argv} exited {rc}; check {receipt}")
        res["status"] = "complete"
    except BaseException as err:
        res["status"] = "timed_out" if isinstance(err,TimeoutError) else "failed"
        res["error"] = f"{type(err).__name__}: {err}"
        if log.is_file():
            with log.open("rb") as f:
                f.seek(max(0,log.stat().st_size-12288))
                tail = f.read().decode(errors="replace")
            res["oom"] = "OutOfMemoryError" in tail or "CUDA out of memory" in tail
            res["log_tail"] = tail[-1400:]
    finally:
        try:
            if proc is not None:
                stop_child(proc)
        finally:
            if owned and FLAG.is_file() and FLAG.read_text().strip() in (token, ""):
                FLAG.unlink(missing_ok=True)
            res.update(ended_utc=utc(),end=time.time())
            atomic(ROOT/"runs"/(token+".json"),res)
    return int(res["status"]!="complete")


def occupied_seconds(records):
    # Union of active intervals respects the single 4500s Lung job cap even
    # when two arms run side by side, and excludes intervals waiting for GPUs.
    now = time.time()
    intervals = sorted((a["start"],a.get("end",now)) for rec in records for a in rec["attempts"])
    total, last = 0., 0.
    for start,end in intervals:
        total += max(0., end-max(last,start))
        last = max(last,end)
    return total


def refresh(states):
    for name,row in states.items():
        if row["status"] != "running":
            continue
        attempt = row["attempts"][-1]
        result = read(ROOT/"runs"/(attempt["token"]+".json"))
        if not result:
            if stamp(attempt["pid"]) == attempt["pid_start"]:
                continue
            # A supervisor could have died after publishing all phase receipts.
            ok = all(phase_ok(p) for p in JOBS[name].phases)
            result = {"status":"complete" if ok else "failed","end":time.time(),
                      "error":"worker exited without final receipt"}
        attempt.update(result)
        row["status"] = result["status"]
        if result.get("oom") and len(row["attempts"]) < 2 and occupied_seconds([row])+120 < JOBS[name].cap:
            row.update(status="pending",retry_after=time.time()+120)


def dispatch(job, row, gpu, seconds):
    fd = try_lock(LOCKS/f"global_gpu{gpu}.lock")
    if fd is None:
        return False
    try:
        if not admissible(gpu,gpus()[str(gpu)]):
            return False
        if job.exclusive:
            if FLAG.exists():
                return False
            try:
                verify_idle(gpu)
            except RuntimeError:
                return False
        token = uuid.uuid4().hex
        with (ROOT/"logs"/(job.name+"_worker.log")).open("ab",buffering=0) as log:
            proc = subprocess.Popen([str(PYTHON),"-B",str(Path(__file__).resolve()),"--worker",job.name,
                                     "--gpu",str(gpu),"--token",token,"--seconds",str(seconds),"--lease-fd",str(fd)],
                                    cwd=ROOT,env=run_env(gpu),pass_fds=(fd,),stdout=log,stderr=subprocess.STDOUT,
                                    start_new_session=True)
        row["attempts"].append({"token":token,"pid":proc.pid,"pid_start":stamp(proc.pid),
                                "gpu":gpu,"start":time.time(),"allowance_s":seconds})
        row.update(status="running",reason="",gpu=gpu)
        return True
    finally:
        # The inherited descriptor remains locked until the worker (and its cleanup) exits.
        os.close(fd)


def scheduler():
    for d in (ROOT/"logs", ROOT/"runs", LOCKS):
        d.mkdir(parents=True,exist_ok=True)
    daemon_lock = try_lock(ROOT/"queue.lock")
    if daemon_lock is None:
        raise RuntimeError("Wave 1/2 queue is already active")
    verified = verified_tests()
    state = read(STATE)
    state.update(schema=1,pid=os.getpid(),cpu_verified_utc=verified,screen="stage3_wave12")
    states = state.setdefault("jobs",{})
    for name,job in JOBS.items():
        states.setdefault(name,{"status":"pending","attempts":[],"cap_s":job.cap,
                                "commands":[list(p[0]) for p in job.phases],"dependencies":list(job.needs)})
        states[name]["cap_s"] = job.cap
    idle0 = None
    while True:
        refresh(states)
        # Reap detached direct worker children without signalling unrelated processes.
        while True:
            try:
                pid,_ = os.waitpid(-1,os.WNOHANG)
            except ChildProcessError:
                break
            if not pid:
                break
        wave0 = read(DATA/"stage3-gate1-controls/wave0_status.json").get("overall_status","unknown")
        active = [r for r in states.values() if r["status"]=="running"]
        used = {r["gpu"] for r in active}
        try:
            snap = gpus()
        except (subprocess.SubprocessError, OSError, ValueError) as err:
            state.update(updated_utc=utc(),status="waiting_gpu_inventory",reason=str(err))
            atomic(STATE,state)
            time.sleep(POLL)
            continue
        now = time.monotonic()
        idle0 = (idle0 if idle0 is not None else now) if admissible(0,snap["0"]) and 0 not in used else None
        for name,job in JOBS.items():
            row=states[name]
            if row["status"]!="pending":
                continue
            if job.conditional and states["clean_benchmark"]["status"]=="complete":
                fixed=read(ROOT/"E2_Clean/eval.json")["fixed_L16_mean_fg_dice"]
                if not (0 <= fixed <= 1):
                    raise ValueError(f"Invalid fixed-L16 FG fraction: {fixed}")
                if fixed>=.7506:
                    row.update(status="skipped",reason=f"Fixed-L16 FG={fixed}; fallback requires <0.7506")
                    continue
            bad=[n for n in job.needs if states[n]["status"] in ("failed","blocked","timed_out")]
            if bad:
                row.update(status="blocked",reason="Failed prerequisites: "+",".join(bad))
                continue
            if any(states[n]["status"]!="complete" for n in job.needs):
                row["reason"]="waiting_prerequisite";continue
            if job.lung_data:
                if any(states[x]["status"] not in ENDED for x in ("clean_benchmark","bridged_benchmark","arm_b")):
                    row["reason"]="waiting_wave1";continue
                if not lung_ready():
                    row["reason"]="waiting_Task06_extraction";continue
            if any(JOBS[n].exclusive and r["status"]=="running" for n,r in states.items()) or job.exclusive and used:
                row["reason"]="waiting_exclusive_window";continue
            if time.time() < row.get("retry_after",0):
                row["reason"]="OOM_cooldown";continue
            cap_rows=[row]
            remaining=job.cap-occupied_seconds(cap_rows)
            if remaining<=0:
                row.update(status="timed_out",reason="active wall-clock cap exhausted");continue
            candidates=[]
            if job.gpu0 and idle0 is not None and now-idle0>=20 and 0 not in used:
                candidates.append(0)
            if (1 not in used and admissible(1,snap["1"]) and
                    (wave0 in GOOD or wave0.startswith("failed"))):
                candidates.append(1)
            row["reason"]="waiting_GPU0_two_samples_or_GPU1_Wave0_and_global_lock" if job.gpu0 else "waiting_GPU1_Wave0_and_global_lock"
            for gpu in candidates:
                if dispatch(job,row,gpu,remaining):
                    used.add(gpu)
                    if gpu==0:
                        idle0=None
                    atomic(STATE,state)
                    break
        terminal=all(r["status"] in ENDED for r in states.values())
        status="running" if any(r["status"]=="running" for r in states.values()) else "waiting"
        if terminal:
            status="complete" if all(r["status"] in ("complete","skipped") for r in states.values()) else "finished_with_failures"
        state.update(updated_utc=utc(),status=status,gpus=snap,wave0=wave0,
                     gpu0_continuous_idle_s=round(now-idle0,2) if idle0 is not None else 0,
                     per_lung_cap_s=3600)
        atomic(STATE,state)
        if terminal:
            return
        time.sleep(POLL)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--worker",choices=JOBS)
    parser.add_argument("--gpu",type=int,choices=(0,1))
    parser.add_argument("--token")
    parser.add_argument("--seconds",type=float)
    parser.add_argument("--lease-fd",type=int)
    args=parser.parse_args()
    if args.worker:
        sys.exit(worker(JOBS[args.worker],args.gpu,args.token,args.seconds,args.lease_fd))
    scheduler()
