"""Finite, preregistered E1 comparisons used to authorize the Stage-2 E2 branch."""
import hashlib
import json
import math
from pathlib import Path

ROOT = Path("/data2/primus-baseline/loop-v2/stage2")
PRIMARY = {"S0":"L16","S2":"L8","S2a":"L8","S1":"L16","S1c":"L16","S1f":"L16"}


def read_if_exists(path):
    return json.loads(path.read_text()) if path.is_file() else None


def decide(evaluations, terminal, budgets):
    rows = {}
    invalid = {}
    for arm, data in evaluations.items():
        if not data or data.get("status")!="complete" or data.get("complete_cases")!=98:
            invalid[arm]="missing complete 98-case endpoint"
            continue
        try:
            b=budgets.get(arm) or {}
            events=b.get("events") or []
            expected=["align","train","eval"] if arm in ("S2a","S1c") else ["train","eval"]
            times=[r["wall_seconds"] for r in events]
            if (b.get("arm")!=arm or b.get("arm_limit_seconds")!=3150 or [r["phase"] for r in events]!=expected
                    or any(r["status"]!="complete" for r in events)
                    or any(not math.isfinite(x) or x<0 for x in times) or sum(times)>3150):
                invalid[arm]="missing successfully committed phases within the arm budget"
                continue
            item = data["depths"][PRIMARY[arm]]
            metrics = item["metrics"];cases=item["cases"]
            actual_hash=hashlib.sha256(json.dumps(sorted(cases),sort_keys=True,separators=(",",":")).encode()).hexdigest()
            if (data["arm"]!=arm or len(cases)!=98 or item["spatial_windows"]!=9949
                    or metrics["cases"]!=98 or actual_hash!=data["case_manifest_sha256"]
                    or item["multimodal"]["val16"]["n"]!=16 or not data["checkpoint"]["sample_stream_sha256"]):
                invalid[arm]="unmatched patient, window, crop or probe manifest"
                continue
            values=(metrics["mean_fg_dice"],metrics["regions"]["tumor"]["dice"],item["multimodal"]["val16"]["cos_proj"])
            if (any(v is None or not math.isfinite(v) for v in values)
                    or not (0<=values[0]<=1 and 0<=values[1]<=1 and -1.00001<=values[2]<=1.00001)):
                invalid[arm]="invalid primary metrics"
                continue
        except (KeyError,TypeError,ValueError) as exc:
            invalid[arm]=f"invalid issued endpoint or phase receipt: {exc}"
            continue
        rows[arm]={"depth":PRIMARY[arm],"mean_fg":values[0],"tumor":values[1],"val16_cos_proj":values[2],
                   "case_sha256":data["case_manifest_sha256"],"sample_sha256":data["checkpoint"]["sample_stream_sha256"]}
    ref = rows.get("S2a")
    contrasts={}
    positive=[]
    for arm in ("S1","S1f"):
        if arm not in rows or not ref:
            continue
        val=rows[arm]
        if val["case_sha256"]!=ref["case_sha256"] or val["sample_sha256"]!=ref["sample_sha256"]:
            invalid[arm]="unmatched cases or training crop sequence"
            continue
        fg=val["mean_fg"]-ref["mean_fg"];tumor=val["tumor"]-ref["tumor"]
        sem_ok=val["val16_cos_proj"]>=.95 if arm=="S1f" else True
        go=fg>=.03-1e-12 and tumor>=.02-1e-12 and sem_ok
        pivot=(arm=="S1" and abs(fg)<=.015+1e-12)
        contrasts[arm]={"delta_mean_fg_pp":100*fg,"delta_tumor_pp":100*tumor,
                        "go":go,"pivot":pivot,"projection_gate_passed":sem_ok if arm=="S1f" else None}
        if go or pivot:
            positive.append(arm)
    if any(c["go"] for c in contrasts.values()):
        decision="GO"
    elif any(c["pivot"] for c in contrasts.values()):
        decision="PIVOT"
    elif len(contrasts)==2:
        decision="NO_TRIGGER"
    else:
        decision="INSUFFICIENT_EVIDENCE"
    seq,cyc = rows.get("S1"),rows.get("S1c")
    cycle=None
    if seq and cyc and (seq['case_sha256'],seq['sample_sha256'])==(cyc['case_sha256'],cyc['sample_sha256']):
        cycle={"delta_cycle_minus_sequence_mean_fg_pp":100*(cyc["mean_fg"]-seq["mean_fg"]),
               "delta_cycle_minus_sequence_tumor_pp":100*(cyc["tumor"]-seq["tumor"]),"kill_phase_claim":cyc["mean_fg"]>=seq["mean_fg"]}
    return {"e1_terminal":bool(terminal),"decision":decision,"e2_authorized":bool(terminal and positive),
            "trigger_arms":positive,"primary":rows,"ineligible":invalid,"contrasts_vs_S2a":contrasts,
            "cycle_vs_sequence":cycle,"primary_cos_proj":"L16, fixed 16 validation crops"}


def read_remote_gate():
    state=read_if_exists(ROOT/"e1_matrix.json") or {}
    terminal=state.get("status") in ("complete","partial","stopped")
    endpoints={arm:read_if_exists(ROOT/arm/"eval.json") for arm in PRIMARY}
    budgets={arm:read_if_exists(ROOT/arm/"budget.json") for arm in PRIMARY}
    return decide(endpoints,terminal,budgets)


def publish():
    gate=read_remote_gate()
    if not gate["e1_terminal"]:
        raise RuntimeError("E1 is still running")
    path=ROOT/"e1_decision.json"
    if path.exists():
        if read_if_exists(path)!=gate:
            raise RuntimeError("An existing E1 gate receipt differs from current endpoints")
    else:
        tmp=path.with_suffix(".tmp")
        tmp.write_text(json.dumps(gate,indent=2,allow_nan=False)+"\n")
        tmp.replace(path)
    print(json.dumps(gate,allow_nan=False))


if __name__=="__main__":
    publish()
