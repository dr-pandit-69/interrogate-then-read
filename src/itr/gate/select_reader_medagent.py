import json, os, sys, time
from itr.common import ITR
from itr.analysis.compare import compare, within_tol
from itr.analysis.compare import realised

QUEUE = os.path.join(ITR, "configs/extended/queue.json")


def add_rows(rows, dry=False):
    q = json.load(open(QUEUE)) if os.path.exists(QUEUE) else []
    have = {e["run_id"] for e in q}
    new = [r for r in rows if r["run_id"] not in have]
    if not dry:
        json.dump(q + new, open(QUEUE, "w"), indent=1)
    return new
from itr.run.medagent_development import prow

FP = os.path.join(ITR, "configs/extended/FROZEN_MEDAGENT.json")
B = "medagent"


def itr_cfg(tag, reader, theta, lab, repair):
    ctrl = os.path.join(ITR, "configs/extended", f"controller_{B}_{tag}.pkl")
    c = {"method": f"itr4_{tag}", "obs_mode": "gate", "dtv": True, "controller": ctrl, "theta": theta, "read_rate_label": lab, "reader": reader}
    return dict(c, repair="s1", tau_r=0.7) if repair else c


def dev_cfgs(tag, reader):
    F = json.load(open(FP))["settings"][B]
    G = json.load(open(os.path.join(ITR, "results/extended", f"gate_v4_{B}_{tag}.json")))["result"]["with_confidence"]
    return {lab: itr_cfg(tag, reader, float(G["a2_thetas"][lab]), lab, F["repair_on"]) for lab in ("0", "30", "60")}


def choose(tag, reader):
    F = json.load(open(FP)); f = F["settings"][B]
    ref, full = f["a2_reference"], f"{B}_dev_full_s0"
    arms = {}
    for lab in ("0", "30", "60"):
        run = f"{B}_dev_itr4{tag}r{lab}_s0"
        c = compare(run, full)
        if not c.get("n") or c.get("status") != "done":
            raise RuntimeError(f"NOT COMPLETE {run} {c.get('status')}")
        ct = compare(run, ref) if ref != full else c
        arms[lab] = dict(run=run, succ=c["succ_count_m"], n=c["n"], input_m=c["input_m"], success_m=c["success_m"], within_tol=bool(within_tol(ct)),
                         read_rate=c.get("read_rate"))
    ok = [(lab, a) for lab, a in arms.items() if a["within_tol"]]
    lab = min(ok, key=lambda t: (t[1]["input_m"], -t[1]["success_m"]))[0] if ok else "60"
    G = json.load(open(os.path.join(ITR, "results/extended", f"gate_v4_{B}_{tag}.json")))["result"]["with_confidence"]
    cfg = dict(itr_cfg(tag, reader, float(G["a2_thetas"][lab]), lab, f["repair_on"]))
    rr, ndec, _ = realised(arms[lab]["run"])
    rec = dict(reader=reader, choice=f"r{lab}", note=None if ok else "no read rate within tolerance; the 60% point is kept", arms=arms, cfg=cfg,
               gate_auroc=G.get("auroc"), gate_auroc_ci=G.get("auroc_ci"), realised_dev_read_rate=rr, decisions=ndec,
               frozen_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    F.setdefault("readers", {}).setdefault(tag, {})[B] = rec
    os.rename(FP, FP + f".before_{int(time.time())}")
    json.dump(F, open(FP, "w"), indent=1, default=str)
    return lab, cfg, rec


def test_rows(tag, cfg, gpu, prio=3, hold=False):
    rows = []
    for sd in (0, 1, 2):
        r = prow(B, f"{B}_test_itr4{tag}_s{sd}", cfg, gpu, 16)
        r.update(split="test", seed=sd, prio=prio, note=f"medagent reader evidence ({tag}), test seed {sd}")
        if hold:
            r["hold"] = True
        rows.append(r)
    return rows


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "choose":
        tag, reader = a[1], a[2]
        lab, cfg, rec = choose(tag, reader)
        print(tag, "choice", f"r{lab}", json.dumps({k: (v["succ"], round(v["input_m"])) for k, v in rec["arms"].items()}))
        g = a[a.index("--queue") + 1] if "--queue" in a else "none"
        if g != "none":
            new = add_rows(test_rows(tag, cfg, g))
            print("queued", [r["run_id"] for r in new])
