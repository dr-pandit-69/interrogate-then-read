import csv, glob, json, os, time
from itr.common import ITR
from itr.analysis.run_stats import run_stats

PLANS = ["latency_plan_ws.json", "latency_plan_ft.json", "latency_plan_hq.json", "latency_plan_mq.json"]
LAB = {"full": "Full", "itr_main": "ITR", "never": "Never(+R)", "thresh": "Thresh(+R)", "mask": "Mask"}


def throughput():
    import numpy as np
    from itr.analysis.compare import load_eps
    pp = os.path.join(ITR, "configs/extended", "throughput_plan.json")
    if not os.path.exists(pp):
        return []
    out = []
    for e in json.load(open(pp)):
        rid = e["run_id"]
        mp = os.path.join(ITR, "runs/extended", rid, "manifest.json")
        if not os.path.exists(mp):
            continue
        m = json.load(open(mp))
        E, _ = load_eps(rid)
        row = dict(e, status=m.get("status"), n=len(E))
        if m.get("status") in ("done", "partial") and m.get("started") and m.get("finished") and E:
            t0 = time.mktime(time.strptime(m["started"][:19], "%Y-%m-%dT%H:%M:%S")); t1 = time.mktime(time.strptime(m["finished"][:19], "%Y-%m-%dT%H:%M:%S"))
            wall = max(t1 - t0, 1.0)
            ws = [x.get("wall_time") or x.get("wall") or 0 for x in E.values()]
            pt = sum(x.get("prompt_tokens", 0) or 0 for x in E.values())
            ct = sum(x.get("cached_tokens", 0) or 0 for x in E.values())
            row.update(wall_s=wall, eph=len(E) / wall * 3600, prompt_tps=pt / wall, uncached_tps=max(pt - ct, 0) / wall,
                       ep_p50=float(np.percentile(ws, 50)) if ws else 0.0, ep_p95=float(np.percentile(ws, 95)) if ws else 0.0,
                       success=float(np.mean([1.0 if x.get("success") else 0.0 for x in E.values()])))
        out.append(row)
    for r in out:
        f = next((x for x in out if x["setting"] == r["setting"] and x["concurrency"] == r["concurrency"] and x["label"] == "full" and x.get("eph")), None)
        r["eph_vs_full"] = (r["eph"] / f["eph"]) if (f and r.get("eph")) else float("nan")
    return out


def main():
    R = dict(generated=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), runs={})
    wins = {}
    for p in glob.glob(os.path.join(ITR, "logs/extended", "latency_windows_latency_plan_*.json")):
        wins.update(json.load(open(p)))
    for plan in PLANS:
        pp = os.path.join(ITR, "configs/extended", plan)
        if not os.path.exists(pp):
            continue
        for e in json.load(open(pp)):
            s = run_stats(e["run_id"], wins.get(e["run_id"]))
            if s:
                R["runs"][e["run_id"]] = dict(label=LAB.get(e["label"], e["label"]), setting=e["setting"], gpu=(wins.get(e["run_id"]) or {}).get("gpu"), **s)
    json.dump(R, open(os.path.join(ITR, "results/extended", "latency.json"), "w"), indent=1, default=float)
    rows = [dict(run=k, **{x: v[x] for x in ("setting", "label", "gpu", "status", "n", "steps", "ep_p50", "ep_p95", "step_p50", "step_p95")})
            for k, v in R["runs"].items()]
    if rows:
        with open(os.path.join(ITR, "results/extended", "latency.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    by = {}
    for rid, r in R["runs"].items():
        by.setdefault(r["setting"], {})[r["label"]] = r
    L = [f"# extended latency (batch 1; agent + reader co-located; one GPU at a time) (generated {R['generated']})", "", "## Bottom line", ""]
    for st, d in by.items():
        f = d.get("Full")
        if f and f.get("ep_p50"):
            parts = [f"{lab} {r['ep_p50']:.1f} s ({r['ep_p50'] / f['ep_p50']:.2f}x)" for lab, r in d.items() if r.get("ep_p50")]
            L.append(f"- **{st}** per-episode p50: " + ", ".join(parts))
    L += ["", "Episodes: 21 per method and setting, the first a warm-up (excluded). webhtml/sciw: the main latency episodes; fever/toolqa: a seeded sample "
          "(random.Random(2026)) of 21 test items; hotpotqa: the first 21 of the sorted test ids shuffled with random.Random(2026); medagent (, small subset): the first 11 "
          "(1 warm-up + 10) of the sorted test task ids shuffled with random.Random(2026). "
          "Rows with status other than done are partial.", "",
          "| setting | method | GPU | status | episodes | steps | s/episode p50 / p95 | s/step p50 / p95 | prefill | decode | reader | env | other | "
          "LLM calls/ep | success % | peak GPU mem (GiB) | prefix-cache hit | other GPUs' util % |", "|---" * 18 + "|"]
    for rid, r in R["runs"].items():
        c = r.get("comp") or {}
        og = ", ".join(f"{k}: {v:.0f}" for k, v in (r.get("other_gpu_util") or {}).items()) or "n/a"
        ph = "n/a" if r.get("prefix_hit") is None else f"{100 * r['prefix_hit']:.0f}%"
        pm = "n/a" if r.get("peak_mem_gib") is None else f"{r['peak_mem_gib']:.1f}"
        L.append(f"| {r['setting']} | {r['label']} | {r.get('gpu')} | {r['status']} | {r['n']} | {r['steps']} | {r['ep_p50']:.1f} / {r['ep_p95']:.1f} | "
                 f"{(r.get('step_p50') or 0):.2f} / {(r.get('step_p95') or 0):.2f} | {c.get('prefill', 0):.3f} | {c.get('decode', 0):.3f} | {c.get('reader', 0):.3f} | "
                 f"{c.get('env', 0):.3f} | {c.get('other', 0):.3f} | {r.get('calls', 0):.1f} | {100 * r.get('success', 0):.0f} | {pm} | {ph} | {og} |")
    L += ["", "Data: results/extended/latency.json, results/extended/latency.csv; sampler: logs/main/latsample_<gpu>.jsonl; windows: logs/extended/latency_windows_*.json.", ""]
    T = throughput()
    if T:
        R["throughput"] = T
        json.dump(R, open(os.path.join(ITR, "results/extended", "latency.json"), "w"), indent=1, default=float)
        L += ["## Throughput at batch scale (§17.2.3)", "",
              "One GPU with its standard servers (9B agent at 0.70, Decider-2B reader co-located) and no other rows. Each configuration runs alone at a "
              "fixed concurrency (parallel episodes) on a seeded sample of test items (webhtml 128 goals, medagent 200 tasks). Episodes/hour = "
              "episodes / wall time of the run; prefill tokens/s = uncached agent prompt tokens / wall time; episode time = each episode's wall "
              "time under that load.", "",
              "| setting | method | concurrency | status | episodes | wall (min) | episodes/hour | vs Full | agent prompt tokens/s | uncached (prefill) tokens/s | episode p50 / p95 (s) | success % |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for t in T:
            L.append(f"| {t['setting']} | {LAB.get(t['label'], t['label'])} | {t['concurrency']} | {t['status']} | {t['n']} | {t['wall_s'] / 60:.1f} | "
                     f"{t['eph']:.0f} | {t['eph_vs_full']:.2f}x | {t['prompt_tps']:.0f} | {t['uncached_tps']:.0f} | {t['ep_p50']:.1f} / {t['ep_p95']:.1f} | "
                     f"{100 * t['success']:.0f} |" if t.get("wall_s") else f"| {t['setting']} | {t['label']} | {t['concurrency']} | {t['status']} | {t['n']} | - | - | - | - | - | - | - |")
        L += ["", "Data: results/extended/latency.json (throughput); plan configs/extended/throughput_plan.json; log logs/extended/throughput_window.log.", ""]
    open(os.path.join(ITR, "reports/extended", "latency.md"), "w").write("\n".join(L) + "\n")
    print("latency report written", len(R["runs"]), "runs")


if __name__ == "__main__":
    main()
