import json, os, sys
from itr.common import ITR
from itr.benchmarks import registry as PRG

QUEUE = os.path.join(ITR, "configs/extended/queue.json")
R = {"repair": "s1", "tau_r": 0.7}


def itr_cfg(st, theta, label, repair=True, tag="", controller=None):
    c = {"method": "itr4", "obs_mode": "gate", "dtv": True, "controller": controller or os.path.join(ITR, "configs/extended", f"controller_{st}{('_' + tag) if tag else ''}.pkl"),
         "theta": theta, "read_rate_label": label}
    return dict(c, **R) if repair else c


def thresh_cfg(tau, label, repair=True):
    c = {"method": "thresh4", "obs_mode": "thresh", "tau": tau, "read_rate_label": label}
    return dict(c, **R) if repair else c


def add_rows(rows, dry=False):
    q = json.load(open(QUEUE)) if os.path.exists(QUEUE) else []
    have = {e["run_id"] for e in q}
    new = [r for r in rows if r["run_id"] not in have]
    if not dry:
        json.dump(q + new, open(QUEUE, "w"), indent=1)
    return new

METHODS = {"full": {"method": "full"}, "fullR": dict({"method": "full_r"}, **R), "neverR": dict({"method": "never4", "obs_mode": "never"}, **R),
           "paired": {"method": "paired", "obs_mode": "never", "paired": True}}


def prow(name, run_id, cfg, gpu, threads, episodes=None, needs=None):
    m = PRG.mod(name)
    r = dict(run_id=run_id, bench=name, cls="extended", threads=threads, cfg=dict(cfg, agent_max_tokens=int(getattr(m, "AGENT_MAX_TOKENS", 128))), seed=0,
             gpu=gpu, split="dev", env_mode=name, prio=1, split_file=m.SPLITS_FILE, note="decision pilot (dev)")
    if episodes is not None:
        r["episodes"] = list(episodes)
    nd = list(needs or []) + list(getattr(m, "NEEDS", []) or [])
    if name == "medagent" and not any(x.startswith("http:") for x in nd):
        nd.append("http:http://localhost:28500/fhir/metadata")
    if nd:
        r["needs"] = nd
    return r


def stage_a(name, gpu, threads):
    m = PRG.mod(name)
    sp = json.load(open(os.path.join(ITR, m.SPLITS_FILE)))
    rows = [prow(name, f"{name}_dev_paired_s0", METHODS["paired"], gpu, threads, episodes=sp["gate_pairs"])]
    for k in ("full", "fullR", "neverR"):
        rows.append(prow(name, f"{name}_dev_{k}_s0", METHODS[k], gpu, threads))
    return rows


def stage_b(name, gpu, threads, repair):
    G = json.load(open(os.path.join(ITR, "results/extended", f"gate_{name}.json")))["settings"][name]
    th = G["with_confidence"]["a2_thetas"]; ta = G["thresh_taus"]
    ctrl = os.path.join(ITR, "configs/extended", f"controller_{name}.pkl")
    rows = [prow(name, f"{name}_dev_itr4r{lab}_s0", itr_cfg(name, float(th[lab]), lab, repair=repair, controller=ctrl), gpu, threads)
            for lab in ("0", "30", "60")]
    rows.append(prow(name, f"{name}_dev_thresh4r60_s0", thresh_cfg(float(ta["60"]), "60", repair=repair), gpu, threads))
    return rows


def test_rows(name, seeds=(0, 1, 2), prio=0, threads=16):
    m = PRG.mod(name)
    F = json.load(open(os.path.join(ITR, "configs/extended/FROZEN_MEDAGENT.json")))["settings"][name]
    keys = (("full", "full"), ("fullR", "fullR"), ("mask1", "mask1"), ("maskR", "maskR"), ("itr", "itr4"), ("itr_noR", "itr4noR"), ("never", "neverR"),
            ("thresh", "threshR"), ("rand", "randR"), ("llm_read", "llmreadR"), ("summ", "summR"), ("length", "length"))
    rows = []
    for sd in seeds:
        for k, nm in keys:
            r = prow(name, f"{name}_test_{nm}_s{sd}", F[k], "any", threads)
            r.update(split="test", seed=sd, prio=prio + (0 if sd == 0 else 1), note="the user's chosen benchmark, test")
            rows.append(r)
    return rows


def main():
    a = sys.argv[1:]
    if a[0] == "test":
        name = a[1]
        seeds = tuple(int(x) for x in a[2].split(",")) if len(a) > 2 and not a[2].startswith("--") else (0, 1, 2)
        rows = test_rows(name, seeds)
        if "--dry" in a:
            print(len(rows), "rows", [r["run_id"] for r in rows][:14]); return
        new = add_rows(rows)
        print("test rows queued", [r["run_id"] for r in new]); return
    stage, name, gpu = a[0], a[1], a[2]
    threads = int(a[3]) if len(a) > 3 and a[3].isdigit() else 24
    if stage == "stageA":
        rows = stage_a(name, gpu, threads)
    else:
        if "--repair" in a:
            rep = a[a.index("--repair") + 1] == "on"
        else:
            rep = json.load(open(os.path.join(ITR, "results/extended", f"pilot_{name}_A4.json")))["repair_on"]
        rows = stage_b(name, gpu, threads, rep)
    if "--dry" in a:
        print(json.dumps(rows, indent=1)[:3000]); return
    new = add_rows(rows)
    print(stage, name, "queued", [r["run_id"] for r in new])


if __name__ == "__main__":
    main()
