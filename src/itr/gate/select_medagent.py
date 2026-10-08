import glob, gzip, json, os, shutil, sys, time
import numpy as np
from itr.common import ITR
from itr.analysis.compare import compare, within_tol, load_eps
from itr.gate.select_read_rate import better_ref

TITLE = {"kgqa": ("KGQA", "Knowledge-graph QA on WebQSP (RoG subgraphs)"), "medagent": ("MEDAGENT", "MedAgentBench (EHR via FHIR)"),
         "sweloc": ("SWELOC", "SWE-bench Lite code localization")}
TEST_N = {"kgqa": 500, "medagent": 200, "sweloc": 240}
MAIN_ROWS = 12
HARD_STOP = "2026-10-08T12:20:00Z"


def J(p, default=None):
    p = os.path.join(ITR, p)
    return json.load(open(p)) if os.path.exists(p) else default


def status(run):
    m = J(f"runs/extended/{run}/manifest.json", {})
    return m.get("status")


def gate(name):
    from itr.gate.train_extended import train
    r, ctrl = train(name, [f"{name}_dev_paired_s0"])
    out = dict(generated=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), settings={name: r})
    json.dump(out, open(os.path.join(ITR, "results/extended", f"gate_{name}.json"), "w"), indent=1, default=str)
    wc = r.get("with_confidence") or {}
    print(json.dumps(dict(paired=r.get("paired"), gated=r.get("gated"), div=r.get("div_gated"), auroc=wc.get("auroc"), ci=wc.get("auroc_ci"),
                          thetas=wc.get("a2_thetas"), taus=r.get("thresh_taus"), controller=ctrl), default=str))
    if not ctrl:
        sys.exit(2)


def a4(name):
    full, fullR = f"{name}_dev_full_s0", f"{name}_dev_fullR_s0"
    c = compare(fullR, full)
    if not c.get("n") or status(full) != "done" or status(fullR) != "done":
        print("NOT COMPLETE", status(full), status(fullR)); sys.exit(1)
    rep = bool(within_tol(c))
    out = dict(generated=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), repair_on=rep, n=c["n"], succ_fullR=c["succ_count_m"], succ_full=c["succ_count_ref"],
               score_fullR=c["score_m"], score_full=c["score_ref"], rule="repair ON iff Full+R is within tolerance of Full (the repair rule)")
    json.dump(out, open(os.path.join(ITR, "results/extended", f"pilot_{name}_A4.json"), "w"), indent=1)
    print(json.dumps(out))


def obs_lengths(run):
    _, S = load_eps(run, steps=True)
    L = [s.get("L") for steps in S.values() for s in steps if s.get("L") and s.get("obs_id", 1) != 0]
    return L


def gpu_seconds_per_episode(runs):
    t0, t1, n = None, None, 0
    for r in runs:
        m = J(f"runs/extended/{r}/manifest.json", {})
        if m.get("status") != "done" or not m.get("started") or not m.get("finished"):
            continue
        a = time.mktime(time.strptime(m["started"][:19], "%Y-%m-%dT%H:%M:%S")); b = time.mktime(time.strptime(m["finished"][:19], "%Y-%m-%dT%H:%M:%S"))
        t0 = a if t0 is None else min(t0, a); t1 = b if t1 is None else max(t1, b); n += m.get("n_episodes", 0)
    return ((t1 - t0) / n) if (n and t1 and t0 is not None and t1 > t0) else None


def analyse(name):
    full, fullR, never = f"{name}_dev_full_s0", f"{name}_dev_fullR_s0", f"{name}_dev_neverR_s0"
    R = dict(name=name, generated=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    arms = {}
    for lab, run in (("Full", full), ("Full+R", fullR), ("Never+R", never), ("ITR r0", f"{name}_dev_itr4r0_s0"), ("ITR r30", f"{name}_dev_itr4r30_s0"),
                     ("ITR r60", f"{name}_dev_itr4r60_s0"), ("Thresh r60", f"{name}_dev_thresh4r60_s0")):
        c = compare(run, full)
        if c.get("n"):
            c["status"] = status(run)
            arms[lab] = c
    R["arms"] = arms
    if "Full" in arms:
        L = obs_lengths(full)
        if L:
            R["obs_len"] = dict(n=len(L), median=float(np.median(L)), p90=float(np.quantile(L, 0.9)), max=float(max(L)), source=full)
        s = arms["Full"]["success_m"]
        R["full_flag"] = "floor (< 10%)" if s < 0.10 else "ceiling (> 90%)" if s > 0.90 else None
    R["a4"] = J(f"results/extended/pilot_{name}_A4.json")
    G = J(f"results/extended/gate_{name}.json")
    R["gate"] = (G or {}).get("settings", {}).get(name)
    stage_b = [l for l in ("ITR r0", "ITR r30", "ITR r60", "Thresh r60") if l in arms]
    done_b = all(arms[l]["status"] == "done" for l in ("ITR r0", "ITR r30", "ITR r60")) if all(l in arms for l in ("ITR r0", "ITR r30", "ITR r60")) else False
    R["stage_b_complete"] = done_b
    if done_b and R.get("a4") and arms.get("Full+R", {}).get("status") == "done":
        rep = R["a4"]["repair_on"]
        a2_ref = better_ref(full, fullR) if rep else full
        cand = []
        for lab in ("ITR r0", "ITR r30", "ITR r60"):
            ct = compare(arms[lab]["run"], a2_ref)
            arms[lab]["within_tol_a2"] = bool(within_tol(ct))
            if arms[lab]["within_tol_a2"]:
                cand.append((ct["input_m"], -ct["success_m"], lab))
        choice = min(cand)[2] if cand else "ITR r60"
        R["a2"] = dict(reference=a2_ref, choice=choice, note=None if cand else "no ITR read rate within tolerance; the 60% point is kept")
        dref = better_ref(full, fullR)
        c = compare(arms[choice]["run"], dref)
        allowed = max(1, int(round(c["n"] / 30.0)))
        d_points = 100 * (c["success_m"] - c["success_ref"])
        inp = c["input_m"] / c["input_ref"] - 1 if c["input_ref"] else float("nan")
        if d_points >= 3.0 and inp <= -0.30:
            verdict = "Clear win"
        elif (c["succ_count_ref"] - c["succ_count_m"]) <= allowed and inp <= -0.20:
            verdict = "Efficiency"
        else:
            verdict = "No"
        R["decision"] = dict(reference=dref, arm=choice, n=c["n"], succ_itr=c["succ_count_m"], succ_ref=c["succ_count_ref"], points=d_points,
                             succ_diff_ci=c.get("succ_diff"), input_change=inp, input_rel_ci=c.get("input_rel"), allowed_fewer=allowed, verdict=verdict,
                             score_itr=c["score_m"], score_ref=c["score_ref"])
    sec = gpu_seconds_per_episode([full, fullR, never, f"{name}_dev_paired_s0"])
    if sec:
        gh = MAIN_ROWS * 3 * TEST_N[name] * sec / 3600.0
        left = (time.mktime(time.strptime(HARD_STOP, "%Y-%m-%dT%H:%M:%SZ")) - time.mktime(time.gmtime())) / 3600.0
        R["gpu_hours"] = dict(sec_per_episode=sec, test_n=TEST_N[name], rows=MAIN_ROWS, seeds=3, gpu_hours=gh, hours_left_to_hard_stop=left,
                              fits_one_gpu=gh <= left, fits_two_gpus=gh <= 2 * left,
                              method="stage-A window (first start to last finish of Full, Full+R, Never+R and the gate pairs on one GPU) / their episodes")
    json.dump(R, open(os.path.join(ITR, "results/extended", f"pilot_{name}.json"), "w"), indent=1, default=str)
    return R


def pct(x):
    return f"{100 * x:.1f}" if isinstance(x, float) else "-"


def ci(t, p=False):
    if not t:
        return "n/a"
    f = 100 if p else 1
    return f"{f * t[0]:+.1f} [{f * t[1]:+.1f}, {f * t[2]:+.1f}]"


def report(name):
    R = analyse(name)
    short, long_ = TITLE[name]
    setup = os.path.join("pilots", name, "SETUP.md")
    L = [f"# extended pilot: {long_} (dev only) (generated {R['generated']})", "",
         f"Amendments . Setup, data, splits, tools, metrics and the items fixed in advance (typed yes/no questions, exemplars, "
         f"step limit, decode limit, observation cap): `{setup}` (module `src/itr/benchmarks/{name}.py`). Agent Qwen3.5-9B (thinking off), reader "
         "Decider-2B co-located; card budget <= min(250, 25% of L); observations shorter than 2x their card shown in full. Completed runs only.", ""]
    try:
        from itr.benchmarks.registry import mod
        m = mod(name)
        sp = J(m.SPLITS_FILE, {})
        L += ["## Fixed in advance (before any LLM run; see SETUP.md for the exemplars and the tools)", "",
              f"- **Typed yes/no questions:** " + "; ".join(f"{q} \"{t}\"" for q, t, _ in m.YN) + ".",
              f"- **Card items:** {getattr(m, 'AFF_RANK', 'reader')}" + (f" (reader choice: \"{m.AFF_QUESTION}\")" if getattr(m, "AFF_RANK", "reader") == "reader" else " order") +
              f"; p(error) forced read: {getattr(m, 'ERR_QID', None) or 'none'}.",
              f"- **Step limit** {m.STEP_LIMIT}; **decode limit** {m.AGENT_MAX_TOKENS} tokens (all arms).",
              f"- **Splits:** dev {len(sp.get('dev', []))}, gate pairs {len(sp.get('gate_pairs', []))}, later test {len(sp.get('test', []))} (disjoint; `{m.SPLITS_FILE}`).", ""]
    except Exception as e:
        L += [f"(fixed-in-advance block unavailable: {e})", ""]
    a = R["arms"]
    L += ["## Stage A: Full, Full+R, Never+R (dev)", "", "| arm | run | status | n | success % | score | diff vs Full [CI] | agent input | input vs Full % [CI] | LLM calls | steps |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for lab in ("Full", "Full+R", "Never+R"):
        if lab in a:
            c = a[lab]
            L.append(f"| {lab} | {c['run']} | {c['status']} | {c['n']} | {pct(c['success_m'])} | {c['score_m']:.1f} | {ci(c.get('succ_diff')) if lab != 'Full' else '-'} | "
                     f"{c['input_m']:.0f} | {ci(c.get('input_rel'), True) if lab != 'Full' else '-'} | {c['calls_m']:.1f} | {c['steps_m']:.1f} |")
    if "Full" in a:
        L += ["", f"- **Full's absolute success:** {pct(a['Full']['success_m'])}%" + (f" — **{R['full_flag']}**" if R.get("full_flag") else " (no floor/ceiling flag)") + "."]
    if R.get("obs_len"):
        o = R["obs_len"]
        L.append(f"- **Observation length** (tool outputs after the first observation, Full dev run, {o['n']} observations): median {o['median']:.0f} tokens, "
                 f"p90 {o['p90']:.0f}, max {o['max']:.0f}.")
    st = J(f"pilots/{name}/obs_stats.json")
    if st:
        L.append(f"- Precomputed observation statistics (CPU, `pilots/{name}/obs_stats.json`): `{json.dumps(st)[:600]}`")
    if R.get("a4"):
        L.append(f"- **the repair rule (repair):** {'ON' if R['a4']['repair_on'] else 'OFF'}: Full+R {R['a4']['succ_fullR']}/{R['a4']['n']} vs Full {R['a4']['succ_full']}/{R['a4']['n']} "
                 f"(score {R['a4']['score_fullR']:.1f} vs {R['a4']['score_full']:.1f}).")
    g = R.get("gate")
    if g:
        wc = g.get("with_confidence") or {}
        civ = wc.get("auroc_ci")
        L.append(f"- **Gate pairs** ({g.get('episodes')} dev items): {g.get('paired')} paired decisions, {g.get('gated')} gated, divergence "
                 f"{g.get('div_gated', float('nan')):.3f}; controller AUROC {wc.get('auroc', float('nan')):.3f}" + (f" [{civ[0]:.3f}, {civ[1]:.3f}]" if civ else "") +
                 f"; Thresh (conf_min) AUROC {g.get('auroc_thresh') or float('nan'):.3f}; length AUROC {g.get('auroc_length') or float('nan'):.3f}.")
    if R.get("gpu_hours"):
        h = R["gpu_hours"]
        L.append(f"- **Cost of a 3-seed test of the main rows** ({h['rows']} rows x 3 seeds x {h['test_n']} test items): about {h['gpu_hours']:.1f} GPU-hours "
                 f"({h['sec_per_episode']:.1f} GPU-s per episode, {h['method']}); {h['hours_left_to_hard_stop']:.1f} h are left until {HARD_STOP} "
                 f"-> fits on one GPU: {'yes' if h['fits_one_gpu'] else 'no'}, on two: {'yes' if h['fits_two_gpus'] else 'no'} (on top of the paused rows: see the decision report).")
    L += ["", "## Stage B: ITR r0/r30/r60 and Thresh r60 (dev)", ""]
    if any(l in a for l in ("ITR r0", "ITR r30", "ITR r60", "Thresh r60")):
        L += ["| arm | run | status | n | success % | score | diff vs Full [CI] | agent input | input vs Full % [CI] | read rate | within tol. (the read-rate rule ref) |", "|---|---|---|---|---|---|---|---|---|---|---|"]
        for lab in ("ITR r0", "ITR r30", "ITR r60", "Thresh r60"):
            if lab in a:
                c = a[lab]
                rr = f"{100 * c['read_rate']:.0f}%" if c.get("read_rate") is not None else "-"
                L.append(f"| {lab} | {c['run']} | {c['status']} | {c['n']} | {pct(c['success_m'])} | {c['score_m']:.1f} | {ci(c.get('succ_diff'))} | {c['input_m']:.0f} | "
                         f"{ci(c.get('input_rel'), True)} | {rr} | {c.get('within_tol_a2', '-')} |")
    else:
        L.append("(not run yet)")
    if R.get("a2"):
        L += ["", f"- **Read rate:** reference {R['a2']['reference']}; chosen ITR arm: **{R['a2']['choice']}**" + (f" ({R['a2']['note']})" if R['a2'].get('note') else "") + "."]
    if R.get("decision"):
        d = R["decision"]
        L += [f"- **Decision rule (§15.3, fixed in advance):** reference = the better of Full+R and Full = `{d['reference']}`; judged arm = {d['arm']}: "
              f"{d['succ_itr']}/{d['n']} vs {d['succ_ref']}/{d['n']} ({d['points']:+.1f} points, CI {ci(d.get('succ_diff_ci'))}), agent input {100 * d['input_change']:+.1f}% "
              f"(CI {ci(d.get('input_rel_ci'), True)}); tolerance {d['allowed_fewer']} fewer successes. **Verdict: {d['verdict']}.**"]
    L += ["", f"Data: results/extended/pilot_{name}.json; gate: results/extended/gate_{name}.json; Repair: results/extended/pilot_{name}_A4.json.", ""]
    open(os.path.join(ITR, "reports/extended", f"PILOT_{short}.md"), "w").write("\n".join(L) + "\n")
    print(f"PILOT_{short}.md written", json.dumps(R.get("decision") or {}, default=str)[:400])


SEC_PER_EP = {"hotpotqa": 1.2, "fever": 1.0, "toolqa": 2.1, "webshop": 3.5, "scienceworld": 12.0}


def backlog():
    rows, eps, sec = 0, 0, 0.0
    for ver, qp, root in (("extended", "configs/extended/queue.json", "runs/extended"), ("main", "configs/main/queue.json", "runs/main")):
        for e in J(qp, []):
            rid = e["run_id"]
            if rid.split("_")[0] in ("medagent",):
                continue
            m = J(f"{root}/{rid}/manifest.json", {})
            if m.get("status") in ("done", "partial"):
                continue
            if e.get("start_by") and time.time() > time.mktime(time.strptime(e["start_by"], "%Y-%m-%dT%H:%M:%SZ")):
                continue
            n = len(e.get("episodes") or []) or {"hotpotqa": 500, "fever": 500, "toolqa": 575, "webshop": 500, "scienceworld": 149}.get(e["bench"], 500)
            done = len(glob.glob(os.path.join(ITR, root, rid, "eps", "*.json*")))
            left = max(0, n - done)
            rows += 1; eps += left; sec += left * SEC_PER_EP.get(e["bench"], 3.0)
    return dict(rows=rows, episodes=eps, gpu_hours=sec / 3600.0, sec_per_ep=SEC_PER_EP)


def freeze(name):
    import hashlib
    from itr.analysis.compare import realised
    R = J(f"results/extended/pilot_{name}.json")
    if not R or not R.get("a2") or not R.get("a4"):
        print("NOT READY: stage B incomplete or the read-rate rule/the repair rule missing"); sys.exit(1)
    G = J(f"results/extended/gate_{name}.json")["settings"][name]
    g = G["with_confidence"]
    lab = R["a2"]["choice"].split("r")[-1]
    ctrl = os.path.join(ITR, "configs/extended", f"controller_{name}.pkl")
    rep = {"repair": "s1", "tau_r": 0.7} if R["a4"]["repair_on"] else {}
    rr, ndec, lens = realised(f"{name}_dev_itr4r{lab}_s0")
    len_thr = float(np.quantile(lens, 1 - rr)) if (lens and rr) else float("inf")
    mx = {"agent_max_tokens": int(getattr(__import__("itr.benchmarks.registry", fromlist=["mod"]).mod(name), "AGENT_MAX_TOKENS", 128))}
    blk = dict(frozen_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), repair_on=R["a4"]["repair_on"], a2_reference=R["a2"]["reference"],
               itr_read_rate_label=lab, itr_note=R["a2"].get("note"), verdict=(R.get("decision") or {}).get("verdict"),
               controller_sha=hashlib.sha256(open(ctrl, "rb").read()).hexdigest()[:16], gate_auroc=g.get("auroc"), gate_auroc_ci=g.get("auroc_ci"),
               itr=dict({"method": "itr4", "obs_mode": "gate", "dtv": True, "controller": ctrl, "theta": float(g["a2_thetas"][lab]), "read_rate_label": lab}, **rep, **mx),
               itr_noR=dict({"method": "itr4_noR", "obs_mode": "gate", "dtv": True, "controller": ctrl, "theta": float(g["a2_thetas"][lab]), "read_rate_label": lab}, **mx),
               thresh=dict({"method": "thresh4", "obs_mode": "thresh", "tau": float(G["thresh_taus"]["60"]), "read_rate_label": "60",
                            "note": "the pilot ran Thresh r60 only"}, **rep, **mx),
               rand=dict({"method": "rand4", "obs_mode": "rand", "rand_rate": rr or 0.0,
                          "rand_rate_source": f"{name}_dev_itr4r{lab}_s0: realised non-forced read rate over {ndec} controller decisions (dev)"}, **rep, **mx),
               length=dict({"method": "length4", "obs_mode": "length", "len_thr": len_thr}, **rep, **mx),
               never=dict({"method": "never4", "obs_mode": "never"}, **rep, **mx), llm_read=dict({"method": "llm_read4", "obs_mode": "llm_read"}, **rep, **mx),
               summ=dict({"method": "summ4", "obs_mode": "summ", "summ_k": 60}, **rep, **mx), full=dict({"method": "full"}, **mx),
               fullR=dict({"method": "full_r", "repair": "s1", "tau_r": 0.7}, **mx), mask1=dict({"method": "mask", "obs_mode": "mask", "mask_w": 1}, **mx),
               maskR=dict({"method": "mask_r", "obs_mode": "mask", "mask_w": 1}, **rep, **mx))
    p = os.path.join(ITR, "configs/extended/FROZEN_MEDAGENT.json")
    F = json.load(open(p)) if os.path.exists(p) else {"_note": "decision pilots: dev-derived configurations for a possible test run (FROZEN.json untouched)", "settings": {}}
    if name in F["settings"]:
        print("already frozen", name); return
    F["settings"][name] = blk
    json.dump(F, open(p, "w"), indent=1, default=str)
    print("frozen", name, json.dumps({k: blk[k] for k in ("repair_on", "itr_read_rate_label", "verdict")}), "theta", blk["itr"]["theta"], "rand", blk["rand"]["rand_rate"])


def decision():
    rows = []
    for name in ("medagent",):
        R = J(f"results/extended/pilot_{name}.json")
        rows.append((name, R))
    order = {"Clear win": 0, "Efficiency": 1, "No": 2}

    def key(t):
        d = (t[1] or {}).get("decision")
        return (order.get(d["verdict"], 3), -d["points"], d["input_change"]) if d else (4, 0, 0)
    L = [f"# extended pilots: decision (generated {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())})", "",
         "Three candidate benchmarks with WebShop-HTML's structure (long, mostly filler observations; the next action is chosen from a list inside "
         "the observation), piloted on dev only (Amendments , ). Rule fixed in advance (§15.3): reference = the better of Full+R "
         "and Full; judged arm = the the read-rate rule-chosen ITR arm. **Clear win:** ITR >= 3 points above the reference and >= 30% less agent input. "
         "**Efficiency:** within tolerance (at most max(1, round(n/30)) fewer successes) and >= 20% less agent input. **No:** anything else.", "",
         "| rank | benchmark | verdict | ITR arm (the read-rate rule) | ITR vs reference (points) [CI] | agent input vs reference | Full success % (flag) | Never+R success % | "
         "obs. length median / p90 | 3-seed test GPU-hours (fits by 10:30Z?) | report |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for i, (name, R) in enumerate(sorted(rows, key=key)):
        short, long_ = TITLE[name]
        if not R:
            L.append(f"| {i + 1} | {long_} | not run | | | | | | | | PILOT_{short}.md |"); continue
        d, a = R.get("decision") or {}, R.get("arms") or {}
        f = a.get("Full"); nv = a.get("Never+R"); o = R.get("obs_len") or {}; h = R.get("gpu_hours") or {}
        L.append(f"| {i + 1} | {long_} | {d.get('verdict', 'stage B incomplete')} | {d.get('arm', '-')} | "
                 + (f"{ci(d.get('succ_diff_ci'))}" if d else "-") + " | "
                 + (f"{100 * d['input_change']:+.1f}%" if d else "-") + " | "
                 + (f"{pct(f['success_m'])}" + (f" ({R['full_flag']})" if R.get('full_flag') else "") if f else "-") + " | "
                 + (pct(nv["success_m"]) if nv else "-") + " | "
                 + (f"{o['median']:.0f} / {o['p90']:.0f}" if o else "-") + " | "
                 + (f"{h['gpu_hours']:.1f} ({'1 GPU' if h['fits_one_gpu'] else '2 GPUs' if h['fits_two_gpus'] else 'no'})" if h else "-")
                 + f" | PILOT_{short}.md |")
    bl = backlog()
    left = (time.mktime(time.strptime(HARD_STOP, "%Y-%m-%dT%H:%M:%SZ")) - time.mktime(time.gmtime())) / 3600.0
    L += ["", "GPU-hours: the 12 main-table rows x 3 seeds on the later test split (kgqa 500, medagent 200, sweloc 240 items), from the measured stage-A "
          "throughput on one dedicated GPU. 'Fits' compares with the hours left until 2026-10-08 10:30Z on one or two GPUs.", "",
          f"**Competing work:** the paused / queued rows need roughly {bl['gpu_hours']:.0f} GPU-hours ({bl['rows']} unfinished rows; "
          f"{bl['episodes']} episodes left; per-setting GPU-seconds per episode {json.dumps(bl['sec_per_ep'])}, measured in this run at full batching). "
          f"{left:.1f} h x 2 GPUs = {2 * left:.0f} GPU-hours are left until the hard stop, so a chosen benchmark's 3-seed test "
          + ("fits next to the whole backlog." if bl['gpu_hours'] + 7 <= 2 * left else "competes with the backlog (the lowest priorities would be dropped first, as SCHEDULE_EXTENDED.md says)."), ""]
    nt = os.path.join(ITR, "reports/extended", ".pilot_notes.md")
    if os.path.exists(nt):
        L += [open(nt).read().strip(), ""]
    p = os.path.join(ITR, "reports/extended", "pilots_decision.md")
    open(p, "w").write("\n".join(L) + "\n")
    shutil.copy(p, os.path.expanduser("./pilots_decision.md"))
    print("pilots_decision.md written and copied")


if __name__ == "__main__":
    a = sys.argv[1:]
    {"gate": lambda: gate(a[1]), "a4": lambda: a4(a[1]), "report": lambda: report(a[1]), "freeze": lambda: freeze(a[1]), "decision": decision}[a[0]]()
