import glob, json, os, sys, time
import numpy as np
from itr.common import ITR
from itr.analysis.systems import step_latencies
from itr.analysis.compare import load_eps, manifest


def window_stats(gpu, t0, t1):
    rows = []
    p = os.path.join(ITR, "logs/main", f"latsample_{gpu}.jsonl")
    if os.path.exists(p):
        for ln in open(p):
            try:
                d = json.loads(ln)
            except Exception:
                continue
            if t0 <= d["t"] <= t1:
                rows.append(d)
    if not rows:
        return {}
    mem = [r["mem_mib"] for r in rows if "mem_mib" in r]
    q = [r for r in rows if "prefix_cache_queries_total" in r]
    hit = None
    if len(q) >= 2 and q[-1]["prefix_cache_queries_total"] > q[0]["prefix_cache_queries_total"]:
        hit = (q[-1]["prefix_cache_hits_total"] - q[0]["prefix_cache_hits_total"]) / (q[-1]["prefix_cache_queries_total"] - q[0]["prefix_cache_queries_total"])
    other = {}
    for r in rows:
        for k, v in (r.get("other_gpus") or {}).items():
            if v is not None:
                other.setdefault(k, []).append(v)
    return dict(peak_mem_gib=max(mem) / 1024 if mem else None, prefix_hit=hit, other_gpu_util={k: float(np.mean(v)) for k, v in other.items()},
                samples=len(rows))


def run_stats(run, win):
    E, S = load_eps(run, steps=True)
    man = manifest(run)
    warm = set(man.get("cfg", {}).get("warmup_episodes", []))
    meas = [k for k in E if k not in warm]
    if not meas:
        return None
    rows = []
    for k in meas:
        st = [s for s in S[k] if "wall_end" in s]
        rows += step_latencies(st)
    w = [E[k]["wall_time"] for k in meas]
    tot = [r["total"] for r in rows]
    comp = {c: float(np.mean([r[c] for r in rows])) for c in ("prefill", "decode", "reader", "env", "controller", "other")} if rows else {}
    out = dict(status=man.get("status"), n=len(meas), steps=len(rows), ep_p50=float(np.percentile(w, 50)), ep_p95=float(np.percentile(w, 95)),
               ep_mean=float(np.mean(w)), step_p50=float(np.percentile(tot, 50)) if tot else None, step_p95=float(np.percentile(tot, 95)) if tot else None,
               step_mean=float(np.mean(tot)) if tot else None, comp=comp, calls=float(np.mean([E[k]["agent_calls"] for k in meas])),
               success=float(np.mean([E[k]["success"] for k in meas])), score=float(np.mean([E[k]["score"] for k in meas])))
    if win:
        out.update(window_stats(win["gpu"], win["t0"], win["t1"]))
    return out


def main():
    tag = sys.argv[1]
    title = sys.argv[2] if len(sys.argv) > 2 else "latency (batch 1)"
    plan = json.load(open(os.path.join(ITR, "configs/main", f"latency_plan_{tag}.json")))
    wins = {}
    for p in glob.glob(os.path.join(ITR, "logs/main", f"latency_windows_latency_plan_{tag}_*.json")):
        wins.update(json.load(open(p)))
    R = dict(generated=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), runs={})
    for e in plan:
        s = run_stats(e["run_id"], wins.get(e["run_id"]))
        if s:
            R["runs"][e["run_id"]] = dict(label=e.get("label", e["run_id"]), setting=e.get("setting"), **s)
    json.dump(R, open(os.path.join(ITR, "results/main", f"p7_{tag}.json"), "w"), indent=1, default=float)
    L = [f"# {title} (generated {R['generated']})", "", "## Bottom line", ""]
    by = {}
    for rid, r in R["runs"].items():
        by.setdefault(r["setting"], {})[r["label"]] = r
    for st, d in by.items():
        f = d.get("Full")
        if f:
            parts = [f"{lab} {r['ep_p50']:.1f}s ({r['ep_p50'] / f['ep_p50']:.2f}x)" for lab, r in d.items()]
            L.append(f"- **{st}** per-episode p50: " + ", ".join(parts))
    L += ["", "Protocol: batch 1 (one episode at a time), agent (Qwen3.5-9B, vLLM, prefix caching on) and reader (Decider-2B) on the same GPU with "
          "no other run of ours on it; streaming for TTFT; 1 warm-up episode excluded; 10 measured episodes per row. Step = one environment step "
          "(agent call(s) + reader + environment). Prefill = time to first token of the agent call(s); decode = the rest of the call.", "",
          "| setting | method | status | episodes | steps | s/episode p50 / p95 | s/step p50 / p95 | prefill | decode | reader | env | other | LLM calls/ep | success % | peak GPU mem (GiB) | prefix-cache hit | other GPUs' util % (mean) |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for rid, r in R["runs"].items():
        c = r["comp"]
        og = ", ".join(f"{k}: {v:.0f}" for k, v in (r.get("other_gpu_util") or {}).items())
        ph = "n/a" if r.get("prefix_hit") is None else f"{100 * r['prefix_hit']:.0f}%"
        pm = "n/a" if r.get("peak_mem_gib") is None else f"{r['peak_mem_gib']:.1f}"
        L.append(f"| {r['setting']} | {r['label']} | {r['status']} | {r['n']} | {r['steps']} | {r['ep_p50']:.1f} / {r['ep_p95']:.1f} | "
                 f"{r['step_p50']:.2f} / {r['step_p95']:.2f} | {c.get('prefill', 0):.3f} | {c.get('decode', 0):.3f} | {c.get('reader', 0):.3f} | "
                 f"{c.get('env', 0):.3f} | {c.get('other', 0):.3f} | {r['calls']:.1f} | {100 * r['success']:.0f} | {pm} | {ph} | {og} |")
    open(os.path.join(ITR, "reports/main", f"LATENCY_DEVELOPMENT{'' if tag == 'p7' else '_' + tag}.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L[:10]))


if __name__ == "__main__":
    main()
