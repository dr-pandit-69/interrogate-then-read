import csv, json, os, time
import numpy as np
from scipy.stats import binomtest
from itr.common import ITR
from itr.analysis.statistics import per_episode, boot, holm, METRICS

MAIN_MAP = {"full": "full", "mask": "mask1", "fullR_s1": "fullR", "fullR_fuzzy": "fullR_fuzzy", "itr3": "itr", "itr3_noR": "itr_noR",
          "never3": "neverR", "thresh3": "threshR", "rand3": "randR", "llm_read3": "llmreadR", "summ3": "summR", "maskR": "maskR"}
MODEL_TAGS = ("llama31", "gemma3", "gemma3_4b", "phi4mini")
ORDER = ["full", "fullR", "mask1", "maskR", "reference", "itr", "itr_noR", "neverR", "threshR", "randR", "llmreadR", "summR", "length", "lexR",
         "itr_self", "itr_dec4b", "itr_laya", "fullR_fuzzy", "full_4b", "itr_4b"]
LABEL = {"full": "Full", "fullR": "Full+R", "mask1": "Mask (w=1; sciw w=3)", "maskR": "Mask+R (w=1; sciw w=3)", "reference": "Reference (ReAct-5sent / Trunc-500)",
         "itr": "ITR", "itr_noR": "ITR-R (no repair)", "neverR": "Never+R", "threshR": "Thresh+R", "randR": "Rand+R", "llmreadR": "LLM-Read+R",
         "summR": "Summ+R", "length": "Length-gate (+R)", "lexR": "Lexical cards+R (repair pilot)", "itr_self": "ITR Self-Reader", "itr_dec4b": "ITR Decider-4B",
         "itr_laya": "ITR Laya", "fullR_fuzzy": "Full+R (fuzzy repair, main extra)", "full_4b": "Full, 4B agent (repair pilot)",
         "itr_4b": "ITR, 4B agent (repair pilot; diff vs Full-4B)", "itr_intern": "ITR Intern-Decision-4B", "itr_kev": "ITR Kev-0.8B"}
for _mt, _nm in (("llama31", "Llama-3.1-8B"), ("gemma3", "Gemma-3-12B"), ("gemma3_4b", "Gemma-3-4B"), ("phi4mini", "Phi-4-mini")):
    LABEL.update({f"full_{_mt}": f"Full, {_nm} agent", f"itr_{_mt}": f"ITR, {_nm} agent (diff vs its Full)",
                  f"neverR_{_mt}": f"Never+R, {_nm} agent (diff vs its Full)", f"itrlaya_{_mt}": f"ITR + Laya, {_nm} agent (cross)",
                  f"itrintern_{_mt}": f"ITR + Intern-Decision-4B, {_nm} agent (cross)"})


EXCLUDED = (json.load(open(os.path.join(ITR, "configs/extended/excluded_runs.json"))).get("runs") or {}) if os.path.exists(os.path.join(ITR, "configs/extended/excluded_runs.json")) else {}


def run_status(rid):
    if rid in EXCLUDED:
        return None
    for root in ("runs/extended", "runs/main"):
        p = os.path.join(ITR, root, rid, "manifest.json")
        if os.path.exists(p):
            return json.load(open(p)).get("status")
    return None


def add_seeds(rows):
    for k, spec in rows.items():
        sd = spec["seeds"]
        if list(sd) != ["0"] or not sd["0"].endswith("_s0"):
            continue
        for s_ in ("1", "2"):
            rid = sd["0"][:-1] + s_
            if run_status(rid) in ("done", "partial"):
                sd[s_] = rid
    return rows


MEDAGENT_NOTE = ("Success = MedAgentBench's own grader (refsol; score = 100 x success, no partial credit); 200 held-out test tasks, 20 per task "
                 "category; frozen pilot configuration (configs/extended/FROZEN_MEDAGENT.json: repair ON, ITR r0 = forced reads only). Not run (): "
                 "Rand+R - its dev-derived rate is 0 (ITR r0 makes no non-forced reads), so it would be Never+R plus the forced reads; the length "
                 "gate - its dev threshold is inf (dev read rate 0). Placement: Full and Mask on GPU 0 (no reader calls), reader-using arms on GPU 1 (E11). "
                 "Batch-1 latency (p50, 11 test tasks): latency.md (window lat_mq).")


def medagent_extra(T):
    from itr.analysis.statistics import per_episode
    from itr.analysis.compare import load_eps
    out = dict(categories={}, obs_len=None)
    for m, spec in (T.get("medagent") or {}).items():
        cur, stat = per_episode(spec["seeds"], spec.get("agent", "9b"))
        if not cur:
            continue
        by = {}
        for eid, v in cur.items():
            by.setdefault(eid.split("_")[0], []).append(v["success"])
        out["categories"][m] = {c: dict(n=len(x), success=float(np.mean(x))) for c, x in sorted(by.items(), key=lambda t: int(t[0][4:]) if t[0][4:].isdigit() else 99)}
    if run_status("medagent_test_full_s0"):
        _, S = load_eps("medagent_test_full_s0", steps=True)
        L = [s_.get("L") for st_ in S.values() for s_ in st_ if s_.get("L") and s_.get("obs_id", 1) != 0]
        if L:
            out["obs_len"] = dict(n=len(L), median=float(np.median(L)), p90=float(np.quantile(L, 0.9)), max=float(max(L)), source="medagent_test_full_s0")
    return out


def medagent_section(X):
    L = ["## medagent: success by task category (; seed-averaged per episode; n per category in brackets)", ""]
    cats = sorted({c for v in X["categories"].values() for c in v}, key=lambda c: int(c[4:]) if c[4:].isdigit() else 99)
    if cats:
        L += ["| method | " + " | ".join(f"{c} [{next(iter(X['categories'].values())).get(c, {}).get('n', '-')}]" for c in cats) + " |", "|---" * (len(cats) + 1) + "|"]
        for m in [m for m in ORDER if m in X["categories"]] + [m for m in X["categories"] if m not in ORDER]:
            v = X["categories"][m]
            L.append(f"| {LABEL.get(m, m)} | " + " | ".join(f"{100 * v[c]['success']:.0f}" if c in v else "-" for c in cats) + " |")
        if "itr" in X["categories"] and "full" in X["categories"]:
            a, b = X["categories"]["itr"], X["categories"]["full"]
            L.append("| ITR - Full (points) | " + " | ".join(f"{100 * (a[c]['success'] - b[c]['success']):+.0f}" if (c in a and c in b) else "-" for c in cats) + " |")
        L += ["", "Categories follow MedAgentBench's task ids (task1-task10); task3 and task8 are POST-only (no GET observation to card).", ""]
    if X.get("obs_len"):
        o = X["obs_len"]
        L += [f"**medagent observation lengths** (tool outputs after the first observation, {o['source']}, {o['n']} observations): median {o['median']:.0f} "
              f"tokens, p90 {o['p90']:.0f}, max {o['max']:.0f} (GET JSON capped at 12,000 tokens).", ""]
    return L


def ext_table():
    T = {}
    for b in ("fever", "toolqa", "hotpotqa", "medagent"):
        if not run_status(f"{b}_test_full_s0"):
            continue
        ref = {"toolqa": "trunc500", "medagent": "none"}.get(b, "react5")
        m = {"full": f"{b}_test_full_s{{}}", "itr": f"{b}_test_itr4_s{{}}"}
        single = {"fullR": "fullR", "mask1": "mask1", "maskR": "maskR", "reference": ref, "itr_noR": "itr4noR", "neverR": "neverR", "threshR": "threshR",
                  "randR": "randR", "llmreadR": "llmreadR", "summR": "summR", "length": "length", "lexR": "lexR", "itr_self": "itr4self",
                  "itr_dec4b": "itr4dec4b", "itr_laya": "itr4laya", "itr_intern": "itr4intern", "itr_kev": "itr4kev"}
        rows = {}
        for k, pat in m.items():
            seeds = {str(sd): pat.format(sd) for sd in (0, 1, 2) if run_status(pat.format(sd))}
            if seeds:
                rows[k] = dict(seeds=seeds)
        for k, nm in single.items():
            rid = f"{b}_test_{nm}_s0"
            if run_status(rid):
                rows[k] = dict(seeds={"0": rid})
        for k, nm in (("full_4b", "full_4b"), ("itr_4b", "itr4_4b")):
            rid = f"{b}_test_{nm}_s0"
            if run_status(rid):
                rows[k] = dict(seeds={"0": rid}, agent="4b")
        for mt in MODEL_TAGS:
            for k, nm in ((f"full_{mt}", f"full_{mt}"), (f"itr_{mt}", f"itr4_{mt}"), (f"neverR_{mt}", f"neverR_{mt}"),
                          (f"itrlaya_{mt}", f"itr4laya_{mt}"), (f"itrintern_{mt}", f"itr4intern_{mt}")):
                rid = f"{b}_test_{nm}_s0"
                if run_status(rid):
                    rows[k] = dict(seeds={"0": rid}, agent=mt)
        T[b] = add_seeds(rows)
    return T


def itr_table():
    T = {}
    main = json.load(open(os.path.join(ITR, "configs/main/main_runs.json")))
    seeds3 = json.load(open(os.path.join(ITR, "configs/main/main_runs_3seeds.json"))) if os.path.exists(os.path.join(ITR, "configs/main/main_runs_3seeds.json")) else {}
    for st in ("webhtml", "sciw"):
        rows = {}
        for m3, spec in (main.get(st) or {}).items():
            if spec.get("alias_of") or m3 not in MAIN_MAP:
                continue
            rows[MAIN_MAP[m3]] = dict(seeds=dict(spec["seeds"]))
        for m3, spec in (seeds3.get(st) or {}).items():
            if m3 in MAIN_MAP and len(spec.get("seeds", {})) > 1:
                rows[MAIN_MAP[m3]] = dict(seeds={k: v for k, v in spec["seeds"].items() if v not in EXCLUDED})
        if os.path.exists(os.path.join(ITR, "runs/main", f"{st}_test_length_s0")):
            rows["length"] = dict(seeds={"0": f"{st}_test_length_s0"})
        for k, nm in (("full_4b", "full_4b"), ("itr_4b", "itr3_4b")):
            if os.path.exists(os.path.join(ITR, "runs/extended", f"{st}_test_{nm}_s0")):
                rows[k] = dict(seeds={"0": f"{st}_test_{nm}_s0"}, agent="4b")
        for mt in MODEL_TAGS:
            for k, nm in ((f"full_{mt}", f"full_{mt}"), (f"itr_{mt}", f"itr3_{mt}")):
                if os.path.exists(os.path.join(ITR, "runs/extended", f"{st}_test_{nm}_s0")):
                    rows[k] = dict(seeds={"0": f"{st}_test_{nm}_s0"}, agent=mt)
        T[st] = add_seeds(rows)
    return T


def analyse(methods, ep_filter=None):
    def pe(spec):
        cur, stat = per_episode(spec["seeds"], spec.get("agent", "9b"))
        if ep_filter:
            cur = {k: v for k, v in cur.items() if ep_filter(k)}
        return cur, stat
    if "full" not in methods:
        return {}
    ref9, _ = pe(methods["full"])
    ref4 = pe(methods["full_4b"])[0] if "full_4b" in methods else None
    refm = {mt: pe(methods[f"full_{mt}"])[0] for mt in MODEL_TAGS if f"full_{mt}" in methods}
    rows, pv = {}, {}
    for m, spec in methods.items():
        ref = ref4 if (m.endswith("_4b") and ref4 is not None) else ref9
        mt_ = m.rsplit("_", 1)[-1] if "_" in m else None
        if mt_ in refm:
            ref = refm[mt_]
        cur, stat = pe(spec)
        if not cur:
            rows[m] = dict(status="missing", seeds=stat); continue
        common = sorted(set(cur) & set(ref))
        allk = sorted(cur)
        r = dict(seeds=stat, n=len(cur), n_paired=len(common), complete=all(s_.get("status") == "done" for s_ in stat.values()))
        r["failed"] = int(sum(s_.get("failed", 0) for s_ in stat.values()))
        for k in METRICS:
            v = np.array([cur[e][k] for e in allk])
            r[f"{k}_mean"] = float(np.nanmean(v)) if np.any(~np.isnan(v)) else float("nan")
        vs = np.array([cur[e]["success"] for e in allk]) * 100
        bs = boot(lambda idx: vs[idx].mean(), len(vs))
        r["success_ci"] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
        if m not in ("full", "full_4b") and not m.startswith("full_") and common:
            a = np.array([cur[e]["success"] for e in common]) * 100; b = np.array([ref[e]["success"] for e in common]) * 100
            d = a - b
            bs = boot(lambda idx: d[idx].mean(), len(d))
            r["succ_diff"] = [float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
            r["ni_lower_95"] = float(np.percentile(bs, 5.0)); r["non_inferior_2"] = bool(r["ni_lower_95"] > -2.0)
            for k in ("input", "uncached", "decode", "calls", "weighted", "steps"):
                ok = [e for e in common if not (np.isnan(cur[e][k]) or np.isnan(ref[e][k]))]
                x = np.array([cur[e][k] for e in ok]); y = np.array([ref[e][k] for e in ok])
                if len(y) and y.sum() > 0:
                    bs = boot(lambda idx: x[idx].sum() / max(y[idx].sum(), 1e-9) - 1, len(x))
                    r[f"{k}_rel"] = [float(x.sum() / y.sum() - 1), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
            xa = (np.array([cur[e]["success"] for e in common]) >= 0.5); xb = (np.array([ref[e]["success"] for e in common]) >= 0.5)
            n01, n10 = int(np.sum(~xa & xb)), int(np.sum(xa & ~xb))
            r["mcnemar"] = dict(only_full=n01, only_method=n10, p=float(binomtest(n10, n01 + n10, 0.5).pvalue) if n01 + n10 else 1.0)
            if spec.get("agent", "9b") == "9b":
                pv[m] = r["mcnemar"]["p"]
            else:
                r["mcnemar"]["p_holm"] = r["mcnemar"]["p"]
        r["read_rate"] = (r["read_obs_mean"] / r["gated_mean"]) if r.get("gated_mean") else None
        rows[m] = r
    for (m, _), a in zip(pv.items(), holm(list(pv.values()))):
        rows[m]["mcnemar"]["p_holm"] = a
    return rows


def per_seed(methods, ep_filter=None):
    out = {}
    for m, spec in methods.items():
        if len(spec["seeds"]) <= 1:
            continue
        for sd, rid in spec["seeds"].items():
            sub = {"full": dict(seeds={"0": methods["full"]["seeds"]["0"]})}
            mt_ = m.rsplit("_", 1)[-1] if "_" in m else None
            for ref_m in ([f"full_{mt_}"] if mt_ in MODEL_TAGS else []) + (["full_4b"] if m.endswith("_4b") else []):
                if ref_m in methods and ref_m != m:
                    rs = methods[ref_m]
                    sub[ref_m] = dict(rs, seeds={"0": rs["seeds"]["0"]})
            sub[m] = dict(spec, seeds={sd: rid})
            if m == "full":
                sub = {"full": dict(seeds={sd: rid})}
            out.setdefault(m, {})[sd] = analyse(sub, ep_filter).get(m)
    return out


SETTINGS = [("webtext", None, "webtext"), ("webhtml", None, "webhtml"), ("sciw", None, "sciw"), ("fever", None, "fever"),
            ("toolqa_easy", lambda k: k.startswith("toolqa_easy-"), "toolqa"), ("toolqa_hard", lambda k: k.startswith("toolqa_hard-"), "toolqa"),
            ("toolqa", None, "toolqa"), ("hotpotqa", None, "hotpotqa"), ("medagent", None, "medagent")]


def ci3(t, pct=False):
    if not t:
        return "n/a"
    f = 100 if pct else 1
    return f"{f * t[0]:+.1f} [{f * t[1]:+.1f}, {f * t[2]:+.1f}]"


def write_rows(w, st, m, tag, r):
    for k in METRICS:
        w.writerow([f"itr.{st}.{m}.{tag}.{k}", r.get(f"{k}_mean")])
    w.writerow([f"itr.{st}.{m}.{tag}.n", r["n"]]); w.writerow([f"itr.{st}.{m}.{tag}.failed", r.get("failed", 0)])
    w.writerow([f"itr.{st}.{m}.{tag}.complete", r.get("complete")])
    w.writerow([f"itr.{st}.{m}.{tag}.success_ci_lo", r["success_ci"][0]]); w.writerow([f"itr.{st}.{m}.{tag}.success_ci_hi", r["success_ci"][1]])
    for k in ("succ_diff", "input_rel", "uncached_rel", "decode_rel", "calls_rel", "weighted_rel", "steps_rel"):
        if r.get(k):
            for nm, v in zip(("point", "lo", "hi"), r[k]):
                w.writerow([f"itr.{st}.{m}.{tag}.{k}.{nm}", v])
    if r.get("mcnemar"):
        w.writerow([f"itr.{st}.{m}.{tag}.mcnemar_p", r["mcnemar"]["p"]]); w.writerow([f"itr.{st}.{m}.{tag}.mcnemar_p_holm", r["mcnemar"].get("p_holm")])
        w.writerow([f"itr.{st}.{m}.{tag}.non_inferior_2", r.get("non_inferior_2")])
    if r.get("read_rate") is not None:
        w.writerow([f"itr.{st}.{m}.{tag}.read_rate", r["read_rate"]])


KEYS = """# results/extended/aggregated.csv keys
Format: `extended.<setting>.<method>.<seed|mean>.<metric>`; one value per row (CSV columns key,value). Generated by `python -m itr.analysis.main_results`.
- **setting:** webhtml | sciw (imported from main: runs/main/, configs/main/main_runs*.json) | fever | toolqa_easy | toolqa_hard | toolqa (pooled) |
  hotpotqa (; success = EM, score = 100 x F1) | webtext (repair pilot #8: Full on the WebShop-text test set, the reference for raw HTML; only
  method `full`, seed 0; extra keys `extended.webtext.full.s0.vs_webhtml_itr3.*` and `.vs_webhtml_full.*` = the webhtml row (ITR seed 0 or Full seed 0)
  minus WebShop-text Full on the same 500 goals: n, success_other, success_webtext, succ_diff / score_diff (points) and input_rel / calls_rel
  (ratio of sums - 1), each .point/.lo/.hi with paired bootstrap 95% CIs).
  medagent (MedAgentBench, the user's chosen pilot; 200 test tasks; success = their grader; extra keys
  `extended.medagent.<method>.cat.<taskN>.success|n` = success per task category (seed-averaged per episode) and `extended.medagent.obs_len.median|p90|max|n`
  = observation lengths of medagent_test_full_s0; Rand+R and the length gate are not run: dev rate 0 / threshold inf).
  ALFWorld is not part of extended (archived).
- **method:** full (Full), fullR (Full+R), mask1 (Mask w=1; sciw: main Mask w=3), maskR (Mask+R), reference (fever: ReAct-5sent; toolqa: Trunc-500),
  itr (ITR at its frozen point), itr_noR (ITR without repair), neverR, threshR, randR, llmreadR, summR (card baselines, with repair iff ITR has it),
  length (length-only gate, ), lexR (lexical cards, repair pilot), itr_self / itr_dec4b / itr_laya (ITR with another reader, ),
  fullR_fuzzy (main extra), full_4b / itr_4b (repair pilot: Qwen3.5-4B agent; itr_4b's statistics are vs full_4b);
  model diversity (webhtml, medagent; test seed 0): full_<model>, itr_<model>, neverR_<model> with <model> = llama31 | gemma3 |
  gemma3_4b (fallback) | phi4mini
  (statistics vs full_<model>, i.e. the same agent's Full; outside the Holm family), itr_intern / itr_kev (medagent readers Intern-Decision-4B /
  Kev-0.8B, 9B agent), itrlaya_<model> / itrintern_<model> (cross-combination: the best non-Qwen agent with the Laya / Intern-Decision-4B reader).
- **seed tag:** `s0`, `s1`, `s2` = one seed; `mean` = several seeds, episodes averaged over seeds first. A method with one seed has only `s0`.
- **metrics (per episode, then averaged):** success (0/1; accuracy for fever, ToolQA exact match), score (0-100; webhtml/sciw partial score,
  fever/toolqa 100 x success), steps, calls (agent LLM calls), input (agent input tokens), cached, uncached, decode, reader_calls, reader_tokens,
  summ_tokens, weighted (input + decode + (reader + summariser tokens) x 1.88B/8.95B), invalid, timeout (step limit), drops (context truncations),
  parse_fail, reads_N (read(N) actions), rep_R1/rep_fuzzy/rep_R2/rep_R3/rep_R4 (repairs per rung), inv_proposed, gated, cards, read_obs,
  reader_errors, menus, wall (seconds); n (episodes incl. crashed), failed (crashed twice; counted as failures), complete (all runs done).
- **statistics vs Full (same episodes):** success_ci_lo/hi (95% bootstrap CI of success %), succ_diff.point/lo/hi (points), *_rel.point/lo/hi
  (ratio of sums - 1), mcnemar_p, mcnemar_p_holm (exact McNemar, Holm within the setting), non_inferior_2 (one-sided, delta 2 points),
  read_rate (read observations / gated observations).
"""


WEBTEXT_PAIRS = {"vs_webhtml_itr3": "webhtml_test_itr3_s0", "vs_webhtml_full": "webhtml_test_full_s0"}


def main():
    T = itr_table(); T.update(ext_table())
    if run_status("web_test_full_s0") in ("done", "partial"):
        T["webtext"] = {"full": dict(seeds={"0": "web_test_full_s0"})}
    R = dict(generated=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), settings={}, per_seed={})
    for st, flt, src in SETTINGS:
        methods = {m: T[src][m] for m in sorted(T.get(src, {}), key=lambda m: (ORDER.index(m) if m in ORDER else 99, m))}
        if "full" not in methods:
            continue
        R["settings"][st] = analyse(methods, flt)
        R["per_seed"][st] = per_seed(methods, flt)
    if "medagent" in T:
        R["medagent_extra"] = medagent_extra(T)
    if "webtext" in T:
        from itr.analysis.compare import compare
        R["webtext_pairs"] = {k: compare(run, "web_test_full_s0") for k, run in WEBTEXT_PAIRS.items()}
    os.makedirs(os.path.join(ITR, "results/extended"), exist_ok=True)
    json.dump(R, open(os.path.join(ITR, "results/extended", "main_results.json"), "w"), indent=1, default=float)
    with open(os.path.join(ITR, "results/extended", "aggregated.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["key", "value"])
        for st, rows in R["settings"].items():
            for m, r in rows.items():
                if r.get("status") == "missing":
                    continue
                write_rows(w, st, m, "mean" if len(r["seeds"]) > 1 else "s" + list(r["seeds"])[0], r)
            for m, bys in R["per_seed"][st].items():
                for sd, r in bys.items():
                    if r and r.get("status") != "missing":
                        write_rows(w, st, m, "s" + sd, r)
        for k, c in (R.get("webtext_pairs") or {}).items():
            if not c.get("n"):
                continue
            w.writerow([f"itr.webtext.full.s0.{k}.n", c["n"]])
            w.writerow([f"itr.webtext.full.s0.{k}.success_other", c["success_m"]]); w.writerow([f"itr.webtext.full.s0.{k}.success_webtext", c["success_ref"]])
            for m_ in ("succ_diff", "score_diff", "input_rel", "calls_rel"):
                if c.get(m_):
                    for nm, v in zip(("point", "lo", "hi"), c[m_]):
                        w.writerow([f"itr.webtext.full.s0.{k}.{m_}.{nm}", v])
        for m, cats in ((R.get("medagent_extra") or {}).get("categories") or {}).items():
            for c, v in cats.items():
                w.writerow([f"itr.medagent.{m}.cat.{c}.success", v["success"]]); w.writerow([f"itr.medagent.{m}.cat.{c}.n", v["n"]])
        o = (R.get("medagent_extra") or {}).get("obs_len")
        if o:
            for k in ("median", "p90", "max", "n"):
                w.writerow([f"itr.medagent.obs_len.{k}", o[k]])
    open(os.path.join(ITR, "results/extended", "KEYS.md"), "w").write(KEYS)
    rowsc = []
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        sts = list(R["settings"])
        fig, axs = plt.subplots(2, (len(sts) + 1) // 2, figsize=(5.2 * ((len(sts) + 1) // 2), 8.4))
        for ax, st in zip(np.atleast_1d(axs).ravel(), sts):
            for m, r in R["settings"][st].items():
                if r.get("status") == "missing":
                    continue
                x, y = r["input_mean"] / 1000, r["success_mean"] * 100
                lo, hi = r["success_ci"]
                ax.errorbar([x], [y], yerr=[[y - lo], [hi - y]], fmt="o", capsize=3)
                ax.annotate(m, (x, y), fontsize=7)
                rowsc.append(dict(setting=st, method=m, input_k=x, success=y, success_lo=lo, success_hi=hi, calls=r["calls_mean"], complete=r.get("complete")))
            ax.set_title(st); ax.set_xlabel("agent input tokens / episode (k)"); ax.set_ylabel("success %")
        fig.tight_layout(); fig.savefig(os.path.join(ITR, "results/extended", "fig_tokens_vs_success.png"), dpi=150)
    except Exception as e:
        print("figure failed", e)
    if rowsc:
        with open(os.path.join(ITR, "results/extended", "fig_tokens_vs_success.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rowsc[0])); w.writeheader(); w.writerows(rowsc)
    L = [f"# extended main results (generated {R['generated']})", "",
         "Test sets: webhtml 500 WebShop goals (raw HTML), sciw 149 ScienceWorld episodes (setup_sciw.md), fever 500 claims (167/167/166), "
         "toolqa 575 questions (400 easy, 175 hard), hotpotqa 500 questions (; success = exact match, score = 100 x F1), medagent 200 MedAgentBench test tasks (; success = their "
         "grader). Agent Qwen3.5-9B "
         "(thinking off), reader Decider-2B. Success % with 95% bootstrap CI; "
         "differences vs Full on the same episodes (paired bootstrap, 10,000 resamples); NI = one-sided non-inferiority at 2 points; exact "
         "McNemar, Holm-corrected within a setting. Token/call changes are ratio-of-sums vs Full with paired bootstrap CIs. Crashed-twice "
         "episodes count as failures. **Rows marked (partial) are not final.**", ""]
    for st, rows in R["settings"].items():
        L += [f"## {st}", "", "| method | seeds | n | success % [95% CI] | score | diff vs Full [CI] | NI(2) | McNemar p (Holm) | input (k) | input vs Full % | "
              "uncached (k) | LLM calls | calls vs Full % | weighted vs Full % | read rate | R1/R2/R3/R4 | failed |", "|---" * 17 + "|"]
        if st == "hotpotqa":
            L.insert(len(L) - 2, "Success = exact match (EM); score = 100 x F1 (official HotpotQA normalisation).")
        if st == "medagent":
            L.insert(len(L) - 2, MEDAGENT_NOTE)
        for m, r in rows.items():
            if r.get("status") == "missing":
                continue
            mc = r.get("mcnemar") or {}
            mcs = "" if not mc else f"{mc.get('p', 1):.3g} ({mc.get('p_holm', 1):.3g})"
            ni = "" if "non_inferior_2" not in r else ("yes" if r["non_inferior_2"] else "no")
            rr = "" if r.get("read_rate") is None else f"{100 * r['read_rate']:.0f}%"
            part = "" if r.get("complete") else " (partial)"
            L.append(f"| {LABEL.get(m, m)}{part} | {','.join(r['seeds'])} | {r['n']} | {100 * r['success_mean']:.1f} [{r['success_ci'][0]:.1f}, {r['success_ci'][1]:.1f}] | {r['score_mean']:.1f} | "
                     f"{ci3(r.get('succ_diff'))} | {ni} | {mcs} | {r['input_mean'] / 1000:.1f} | {ci3(r.get('input_rel'), True)} | {r['uncached_mean'] / 1000:.1f} | "
                     f"{r['calls_mean']:.1f} | {ci3(r.get('calls_rel'), True)} | {ci3(r.get('weighted_rel'), True)} | {rr} | "
                     f"{r['rep_R1_mean']:.2f}/{r['rep_R2_mean']:.2f}/{r['rep_R3_mean']:.2f}/{r['rep_R4_mean']:.2f} | {r.get('failed', 0)} |")
        L.append("")
    wp = R.get("webtext_pairs") or {}
    if R.get("medagent_extra"):
        L += medagent_section(R["medagent_extra"])
    if R.get("webtext_pairs"):
        L += ["## Reference: Full on WebShop-text (repair pilot #8; same 500 goals, seed 0; webhtml row minus WebShop-text Full)", "",
              "| webhtml row | n | webhtml success % | WebShop-text Full success % | success diff (points) [95% CI] | score diff [CI] | agent input vs text Full % [CI] |",
              "|---|---|---|---|---|---|---|"]
        for k, lab in (("vs_webhtml_itr3", "ITR (webhtml)"), ("vs_webhtml_full", "Full (webhtml)")):
            c = wp.get(k) or {}
            if c.get("n"):
                L.append(f"| {lab} | {c['n']} | {100 * c['success_m']:.1f} | {100 * c['success_ref']:.1f} | {ci3(c['succ_diff'])} | {ci3(c['score_diff'])} | {ci3(c['input_rel'], True)} |")
        L.append("")
    L += ["![tokens vs success](../results/extended/fig_tokens_vs_success.png)", "", "Figure data: results/extended/fig_tokens_vs_success.csv. Keys: results/extended/KEYS.md.", ""]
    open(os.path.join(ITR, "reports/extended", "main_results.md"), "w").write("\n".join(L) + "\n")
    print("settings:", {st: len(rows) for st, rows in R["settings"].items()})


if __name__ == "__main__":
    main()
