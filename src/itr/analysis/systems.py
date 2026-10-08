import glob, json, os, time
import numpy as np
from itr.common import ITR, RESULTS
from itr.analysis.load import load_run

BENCH = ["alfworld", "scienceworld", "webshop"]
METHODS = ["full", "itr", "thresh", "summ", "mask", "self_reader"]
USD_PER_GPU_HOUR = 2.00


def step_latencies(steps):
    rows, prev_w, prev_t = [], 0.0, {}
    for s in steps:
        if "wall_end" not in s:
            continue
        w = s["wall_end"]; t = s.get("timings", {})
        d = {k: t.get(k, 0.0) - prev_t.get(k, 0.0) for k in set(t) | set(prev_t)}
        calls = [c for c in s.get("agent_calls", [])]
        ttft = sum((c.get("ttft") or 0.0) for c in calls)
        lat = sum((c.get("latency") or 0.0) for c in calls)
        rows.append(dict(total=w - prev_w, env=d.get("env", 0.0), reader=d.get("reader", 0.0) + d.get("reader_alt", 0.0),
                         controller=d.get("controller", 0.0), summ=d.get("summarizer", 0.0), prefill=ttft, decode=max(0.0, lat - ttft)))
        prev_w, prev_t = w, t
    for r in rows:
        r["other"] = max(0.0, r["total"] - r["env"] - r["reader"] - r["controller"] - r["summ"] - r["prefill"] - r["decode"])
    return rows


def nvml_window(gpu, t0, t1):
    path = os.path.join(ITR, f"logs/nvml_{gpu}.jsonl")
    pk, e0, e1 = 0, None, None
    for line in open(path):
        try:
            d = json.loads(line)
        except Exception:
            continue
        if t0 <= d.get("t", 0) <= t1 and "mem_used_mib" in d:
            pk = max(pk, d["mem_used_mib"])
            if d.get("energy_j") is not None:
                e0 = d["energy_j"] if e0 is None else e0; e1 = d["energy_j"]
    return pk / 1024.0, ((e1 - e0) / 3.6e6 if e0 is not None and e1 is not None else None)


def run_window(run):
    man = json.load(open(os.path.join(ITR, "runs", run, "manifest.json")))
    ts = lambda x: time.mktime(time.strptime(x, "%Y-%m-%dT%H:%M:%SZ")) - time.timezone
    return ts(man["started"]), ts(man["finished"]) if man.get("finished") else time.time()


def vllm_window(t0, t1, path=None):
    path = path or os.path.join(ITR, "logs/vllm_metrics_A.jsonl")
    kv, run, pre = [], [], []
    if os.path.exists(path):
        for line in open(path):
            try:
                d = json.loads(line)
            except Exception:
                continue
            if d.get("ok") and t0 <= d.get("t", 0) <= t1:
                kv.append(d.get("vllm:kv_cache_usage_perc", 0.0)); run.append(d.get("vllm:num_requests_running", 0.0))
                pre.append(d.get("vllm:num_preemptions_total", 0.0))
    if not kv:
        return dict(kv_max=float("nan"), kv_mean=float("nan"), running_mean=float("nan"), running_max=float("nan"), preemptions=None)
    return dict(kv_max=float(max(kv)), kv_mean=float(np.mean(kv)), running_mean=float(np.mean(run)), running_max=float(max(run)),
                preemptions=int(pre[-1] - pre[0]))


def nvml_stats(gpu, t0, t1):
    path = os.path.join(ITR, f"logs/nvml_{gpu}.jsonl")
    mem, util = [], []
    for line in open(path):
        try:
            d = json.loads(line)
        except Exception:
            continue
        if t0 <= d.get("t", 0) <= t1 and "mem_used_mib" in d:
            mem.append(d["mem_used_mib"]); util.append(d.get("util_gpu", d.get("util", 0)) or 0)
    if not mem:
        return dict(mem_max_gb=float("nan"), mem_mean_gb=float("nan"), util_mean=float("nan"))
    return dict(mem_max_gb=max(mem) / 1024.0, mem_mean_gb=float(np.mean(mem)) / 1024.0, util_mean=float(np.mean(util)))


def main():
    R = dict(latency={}, nocache={}, throughput={}, memory={}, energy={})
    md = [f"# SYSTEMS_REPORT (Phase 6; generated {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())})", ""]
    for b in BENCH:
        for m in METHODS:
            for tag, store in (("lat", R["latency"]), ("latnc", R["nocache"])):
                run = f"{b}_latency_{m}_{tag}_s0"
                eps, st = load_run(run)
                if not eps:
                    continue
                order = json.load(open(os.path.join(ITR, "runs", run, "manifest.json")))
                wu = 3 if tag == "lat" else 1
                ids = [e for e in order["cfg"].get("episode_order", [])] or None
                eps_sorted = sorted(eps, key=lambda e: e.get("wall_time", 0))
                by = {}
                for s in st:
                    by.setdefault(s["episode_id"], []).append(s)
                meas = [e for e in eps if e["episode_id"] not in set(json.load(open(os.path.join(ITR, "data/manifests/manifests.json")))[b]["latency"][:wu])]
                lat_ep = [e["wall_time"] for e in meas]
                srows = [r for e in meas for r in step_latencies(by[e["episode_id"]])]
                tot = np.array([r["total"] for r in srows]) if srows else np.array([np.nan])
                comp = {k: float(np.mean([r[k] for r in srows])) if srows else float("nan") for k in ("env", "reader", "controller", "summ", "prefill", "decode", "other")}
                t0, t1 = run_window(run)
                pk, kwh = nvml_window("A", t0, t1)
                vw = vllm_window(t0, t1)
                store[f"{b}|{m}"] = dict(n=len(meas), kv_max=vw["kv_max"], preemptions=vw["preemptions"],
                                         ep_latency=float(np.mean(lat_ep)) if lat_ep else float("nan"),
                                         p50=float(np.percentile(tot, 50)), p95=float(np.percentile(tot, 95)), components=comp,
                                         utok=float(np.mean([(e["prompt_tokens"] - e["cached_tokens"]) / 1000 for e in meas])),
                                         peak_mem_gb=pk, kwh=kwh, wall_h=(t1 - t0) / 3600.0)
    for run in sorted(os.path.basename(p) for p in glob.glob(os.path.join(ITR, "runs", "scienceworld_test_*_thr*_s0"))):
        eps, _ = load_run(run, steps=False)
        m, c = run.split("_")[2], int(run.split("_thr")[1].split("_")[0])
        t0, t1 = run_window(run)
        vw = vllm_window(t0, t1); pk, _ = nvml_window("A", t0, t1)
        R["throughput"][f"{m}|{c}"] = dict(episodes=len(eps), hours=(t1 - t0) / 3600.0, eps_per_hour=len(eps) / max((t1 - t0) / 3600.0, 1e-9),
                                           kv_max=vw["kv_max"], running_mean=vw["running_mean"], preemptions=vw["preemptions"], peak_mem_gb=pk)
    for m in ("full", "itr"):
        ok = [int(k.split("|")[1]) for k, v in R["throughput"].items() if k.split("|")[0] == m and v["preemptions"] == 0]
        R["memory"][f"max_concurrency_no_preemption|{m}"] = max(ok) if ok else None
    stops = os.path.join(RESULTS, "phase6", "throughput_stops.txt")
    R["memory"]["sweep_stops"] = open(stops).read().split("\n") if os.path.exists(stops) else []
    cfgp = os.path.join(RESULTS, "phase6", "run_configs.txt")
    if os.path.exists(cfgp):
        win, cur = {}, {}
        for ln in open(cfgp):
            f = ln.split()
            if len(f) >= 3 and f[2] == "start":
                cur[f[0]] = (f[3].split("=")[1] if len(f) > 3 else "?", f[1])
            elif len(f) >= 3 and f[2] == "end" and f[0] in cur:
                cfg, t0s = cur.pop(f[0])
                ts = lambda x: time.mktime(time.strptime(x, "%Y-%m-%dT%H:%M:%SZ")) - time.timezone
                win.setdefault(cfg, []).append((ts(t0s), ts(f[1])))
        for cfg, ws in win.items():
            pk = max(nvml_window("A", a, b_)[0] for a, b_ in ws)
            kv = max((vllm_window(a, b_)["kv_max"] for a, b_ in ws), default=float("nan"))
            R["memory"][f"config|{cfg}"] = dict(peak_mem_gb=pk, kv_max=kv, runs=len(ws))
    st_p, dn_p = os.path.join(RESULTS, "phase6", "STARTED"), os.path.join(RESULTS, "phase6", "DONE")
    if os.path.exists(st_p):
        ts = lambda x: time.mktime(time.strptime(x.strip(), "%Y-%m-%dT%H:%M:%SZ")) - time.timezone
        w0 = ts(open(st_p).read()); w1 = ts(open(dn_p).read()) if os.path.exists(dn_p) else time.time()
        other = []
        for mp in glob.glob(os.path.join(ITR, "runs", "*", "manifest.json")):
            try:
                mm = json.load(open(mp))
                a0 = ts(mm["started"]); a1 = ts(mm["finished"]) if mm.get("finished") else time.time()
            except Exception:
                continue
            rn = os.path.basename(os.path.dirname(mp))
            if a0 < w1 and a1 > w0 and "_latency_" not in rn and "_thr" not in rn:
                other.append(rn)
        R["memory"]["phase6_window"] = dict(start=w0, end=w1, gpuB=nvml_stats("B", w0, w1), gpuA=nvml_stats("A", w0, w1), overlapping_runs=sorted(other))
    s9 = {}
    for m in METHODS:
        per_b = []
        for b in BENCH:
            v = R["latency"].get(f"{b}|{m}")
            run = f"{b}_latency_{m}_lat_s0"
            if not v or v.get("kwh") is None:
                continue
            eps, _ = load_run(run, steps=False)
            wu = set(json.load(open(os.path.join(ITR, "data/manifests/manifests.json")))[b]["latency"][:3])
            tot_w = sum(e["wall_time"] for e in eps); meas_w = sum(e["wall_time"] for e in eps if e["episode_id"] not in wu)
            n_meas = sum(1 for e in eps if e["episode_id"] not in wu)
            if not n_meas or not tot_w:
                continue
            kwh_meas = v["kwh"] * meas_w / tot_w
            per_b.append(dict(kwh=100 * kwh_meas / n_meas, gpuh=100 * meas_w / n_meas / 3600.0))
        if per_b:
            k = float(np.mean([x["kwh"] for x in per_b])); g = float(np.mean([x["gpuh"] for x in per_b]))
            s9[m] = dict(kwh=k, gpuh=g, usd=g * USD_PER_GPU_HOUR, n_benchmarks=len(per_b))
    R["s9"] = s9
    import re
    def vllm_mem(log):
        w = kv = tok = None
        for ln in open(os.path.join(ITR, "logs", log), errors="ignore"):
            m1 = re.search(r"Model loading took ([0-9.]+) GiB", ln); m2 = re.search(r"Available KV cache memory: ([0-9.]+) GiB", ln)
            m3 = re.search(r"GPU KV cache size: ([0-9,]+) tokens", ln)
            if m1: w = float(m1.group(1))
            if m2: kv = float(m2.group(1))
            if m3: tok = int(m3.group(1).replace(",", ""))
        return w, (kv / tok if kv and tok else None)
    w9, b9 = vllm_mem("agentA_9b.log"); w4, b4 = vllm_mem("agentB_4b.log")
    def kv_ep(runs, bpt):
        mx = []
        for r in runs:
            _, st = load_run(r)
            by = {}
            for x in st:
                for c in x.get("agent_calls", []):
                    by[x["episode_id"]] = max(by.get(x["episode_id"], 0), c.get("prompt_tokens") or 0)
            mx += list(by.values())
        return (float(np.mean(mx)) * bpt if mx and bpt else None), len(mx)
    kvf9, nf9 = kv_ep([f"scienceworld_test_full_s{i}" for i in range(3)], b9)
    kvi9, ni9 = kv_ep([f"scienceworld_test_itr_s{i}" for i in range(3)], b9)
    kvf4, _ = kv_ep(["scienceworld_test_full_q4b_s0"], b4)
    kvi4, _ = kv_ep(["scienceworld_test_itr_q4b_s0"], b4)
    def nvml_pid_mib(pid):
        best = None
        for line in open(os.path.join(ITR, "logs/nvml_B.jsonl")):
            if f"[{pid}," in line:
                try:
                    for p_, mib in json.loads(line).get("procs", []):
                        if p_ == pid:
                            best = max(best or 0, mib)
                except Exception:
                    pass
        return best / 1024.0 if best else None
    reader_gib = {"dec2": nvml_pid_mib(1549186), "dec4": nvml_pid_mib(612402), "lux9": None, "self": 0.0}
    lux = os.path.join(ITR, "logs", "lux_check.log")
    if os.path.exists(lux):
        m_ = re.findall(r"max reserved GiB ([0-9.]+)", open(lux).read())
        if m_:
            reader_gib["lux9"] = float(m_[-1])
    over9, over4 = 0.92 * 40.0 - (w9 or 0) - 18.28, 0.30 * 40.0 - (w4 or 0) - 2.15
    s8 = {}
    for row, (w, kf, ki, rd, ov) in {"q9-dec2": (w9, kvf9, kvi9, reader_gib["dec2"], over9), "q9-dec4": (w9, kvf9, kvi9, reader_gib["dec4"], over9),
                                     "q9-lux9": (w9, kvf9, kvi9, reader_gib["lux9"], over9), "q9-self": (w9, kvf9, kvi9, 0.0, over9),
                                     "q4-dec2": (w4, kvf4, kvi4, reader_gib["dec2"], over4)}.items():
        free = (40.0 - w - rd - ov) if (w is not None and rd is not None) else None
        s8[row] = dict(wagent=w, wreader=rd, kvfull=kf, kvitr=ki,
                       concfull=(int(free // kf) if free and kf else None), concitr=(int(free // ki) if free and ki else None))
    pk_f = R["latency"].get("scienceworld|full", {}).get("peak_mem_gb"); pk_i = R["latency"].get("scienceworld|itr", {}).get("peak_mem_gb")
    s8["q9-dec2"].update(peakfull=pk_f, peakitr=pk_i)
    R["s8"] = s8
    json.dump(R, open(os.path.join(RESULTS, "systems.json"), "w"), indent=1)
    md.append("## Latency (batch 1, prefix caching on; 20 measured episodes after 3 warm-up)")
    md.append("| benchmark | method | n | episode latency (s) | step p50 (s) | step p95 (s) | env | reader | controller | summarizer | prefill | decode | other | peak GPU mem (GB) |")
    md.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for k, v in R["latency"].items():
        b, m = k.split("|"); c = v["components"]
        md.append(f"| {b} | {m} | {v['n']} | {v['ep_latency']:.1f} | {v['p50']:.2f} | {v['p95']:.2f} | {c['env']:.3f} | {c['reader']:.3f} | {c['controller']:.4f} | "
                  f"{c['summ']:.3f} | {c['prefill']:.3f} | {c['decode']:.3f} | {c['other']:.3f} | {v['peak_mem_gb']:.1f} |")
    md.append("")
    md.append("## Prefix caching off (10 episodes per benchmark)")
    md.append("| benchmark | method | n | episode latency off (s) | on (s) | uncached tokens off (k) | on (k) |")
    md.append("|---|---|---|---|---|---|---|")
    for k, v in R["nocache"].items():
        on = R["latency"].get(k, {})
        md.append(f"| {k.split('|')[0]} | {k.split('|')[1]} | {v['n']} | {v['ep_latency']:.1f} | {on.get('ep_latency', float('nan')):.1f} | {v['utok']:.1f} | {on.get('utok', float('nan')):.1f} |")
    md.append("")
    md.append("## Throughput (ScienceWorld test episodes in manifest order, 3 x concurrency episodes per point)")
    md.append("| method | concurrency | episodes | hours | episodes/hour | max KV usage | mean running requests | preemptions | peak GPU mem (GB) |")
    md.append("|---|---|---|---|---|---|---|---|---|")
    for k, v in sorted(R["throughput"].items(), key=lambda kv: (kv[0].split("|")[0], int(kv[0].split("|")[1]))):
        md.append(f"| {k.split('|')[0]} | {k.split('|')[1]} | {v['episodes']} | {v['hours']:.2f} | {v['eps_per_hour']:.0f} | "
                  f"{100 * v['kv_max']:.0f}% | {v['running_mean']:.1f} | {v['preemptions']} | {v['peak_mem_gb']:.1f} |")
    md.append("")
    md.append("## Memory")
    for k, v in R["memory"].items():
        if k.startswith("config|"):
            md.append(f"- serving configuration {k.split('|')[1]}: peak GPU memory {v['peak_mem_gb']:.1f} GB (NVML, 1 Hz), max KV-cache usage {100 * v['kv_max']:.0f}% over {v['runs']} runs")
        elif k.startswith("max_concurrency"):
            md.append(f"- largest concurrency without preemption ({k.split('|')[1]}, ScienceWorld): {v}")
    for ln in R["memory"].get("sweep_stops", []):
        if ln.strip():
            md.append(f"- sweep stopped: {ln.strip()} (host RAM of the 30 GiB allocation cgroup)")
    md.append("")
    md.append("## S9: energy, GPU-hours and cost per 100 episodes (batch-1 latency runs, measured episodes, mean over benchmarks; $%.2f/GPU-h assumed)" % USD_PER_GPU_HOUR)
    md.append("| method | kWh | GPU-h | USD | benchmarks |"); md.append("|---|---|---|---|---|")
    for m, v in R.get("s9", {}).items():
        md.append(f"| {m} | {v['kwh']:.3f} | {v['gpuh']:.2f} | {v['usd']:.2f} | {v['n_benchmarks']} |")
    md.append("")
    md.append("## S8: memory per configuration (GiB; KV per ScienceWorld episode = largest prompt x KV bytes/token; Conc. = episodes that fit next to the weights)")
    md.append("| configuration | agent weights | reader | KV/episode Full | KV/episode ITR | peak Full | peak ITR | conc. Full | conc. ITR |")
    md.append("|---|---|---|---|---|---|---|---|---|")
    f2 = lambda x: "n/a" if x is None else (f"{x:.2f}" if isinstance(x, float) else str(x))
    for row, v in R.get("s8", {}).items():
        md.append(f"| {row} | {f2(v.get('wagent'))} | {f2(v.get('wreader'))} | {f2(v.get('kvfull'))} | {f2(v.get('kvitr'))} | {f2(v.get('peakfull'))} | "
                  f"{f2(v.get('peakitr'))} | {f2(v.get('concfull'))} | {f2(v.get('concitr'))} |")
    pw = R["memory"].get("phase6_window")
    if pw:
        md.append("")
        md.append("## Overlap with the other allocation (GPU 1) during Phase 6")
        md.append(f"- GPU 1: mean util {pw['gpuB']['util_mean']:.0f}%, mean memory {pw['gpuB']['mem_mean_gb']:.1f} GB, peak {pw['gpuB']['mem_max_gb']:.1f} GB; "
                  f"GPU 0 mean util {pw['gpuA']['util_mean']:.0f}%")
        md.append(f"- other runs overlapping the window: {', '.join(pw['overlapping_runs']) or 'none'}")
    for name in ("before_reconfig", "configR", "configS", "configRnc", "after", "restored"):
        fp = os.path.join(RESULTS, "phase6", f"nvidia_smi_{name}.txt")
        if os.path.exists(fp):
            md.append(""); md.append(f"### nvidia-smi ({name})"); md.append("```"); md.append(open(fp).read().strip()); md.append("```")
    open(os.path.join(ITR, "reports/SYSTEMS_REPORT.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md)[:3000])


if __name__ == "__main__":
    main()
