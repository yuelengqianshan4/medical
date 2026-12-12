"""Read only the six Stage-2 arm receipts and metrics, emitting completed observations."""
import json
from pathlib import Path
import time

ROOT=Path("/data2/primus-baseline/loop-v2/stage2")
ARMS=("S0","S2","S2a","S1c","S1","S1f")


def read(p):
    return json.loads(p.read_text()) if p.is_file() else None


def emit(kind, **values):
    print(json.dumps({"kind":kind,**values},separators=(",",":"),allow_nan=False),flush=True)


def main():
    seen=set(); previous={}
    while True:
        matrix=read(ROOT/"e1_matrix.json") or {}
        if matrix.get("started_utc") and "start" not in seen:
            emit("launch",matrix=matrix);seen.add("start")
        brief={}
        for arm in ARMS:
            dr=ROOT/arm;ledger=read(dr/"budget.json")
            if not ledger or not ledger["events"]:continue
            active=ledger["events"][-1];p=active["phase"]
            phase=read(dr/(p+".json")) or {}
            if p=="train":
                progress=read(dr/"train.progress.json") or {}
                for v in phase.get("online_validation",[]):
                    k=("online",arm,v["step"])
                    if k not in seen:
                        seen.add(k);emit("online",arm=arm,row=v)
                n=progress.get("step",phase.get("steps",0))
            elif p=="align":
                for step,values in phase.get("milestones",{}).items():
                    k=("align_note",arm,step)
                    if k not in seen:
                        seen.add(k)
                        emit("align_note",arm=arm,step=step,means={depth:row["mean"] for depth,row in values.items()})
                n=phase.get("optimizer_step",0)
            else:
                n=phase.get("complete_cases",0)
            brief[arm]=[p,n,active["status"]]
            final_events=[r for r in ledger["events"] if r["status"]!="running"]
            for event in final_events:
                k=("phase",arm,event["phase"],event["id"],event["status"])
                if k in seen:continue
                seen.add(k)
                finished={r["phase"] for r in final_events}
                state=("complete" if "eval" in finished and all(r["status"]=="complete" for r in final_events)
                       else "in_progress" if all(r["status"]=="complete" for r in final_events) else "stopped")
                body={"arm":arm,"status":state,"budget":ledger}
                for key,name in (("training","train"),("alignment","align"),("evaluation","eval")):
                    if name in finished:body[key]=read(dr/(name+".json"))
                if state=="stopped":
                    err_file=dr/(event["phase"]+".log")
                    if err_file.exists():
                        with err_file.open("rb") as inp:
                            size=inp.seek(0,2);inp.seek(max(0,size-3200))
                            body["diagnostic_log_tail"]=inp.read().decode(errors="replace")
                emit("snapshot",arm=arm,phase=event["phase"],event_status=event["status"],record=body)
        stamp=(matrix.get("status"),matrix.get("phase"),brief)
        if stamp!=previous:
            emit("status",matrix_status=matrix.get("status"),phase=matrix.get("phase"),progress=brief)
            previous=stamp
        if matrix.get("status") in ("partial","complete","stopped"):
            emit("end",matrix=matrix);return
        time.sleep(4)


if __name__=="__main__":
    main()
