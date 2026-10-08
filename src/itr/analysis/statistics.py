import csv, json, os, time
import numpy as np
from scipy.stats import binomtest
from itr.common import ITR
from itr.analysis.compare import load_eps, metrics, manifest, failed_eps

B = 10000
METRICS = ("success", "score", "steps", "calls", "input", "cached", "uncached", "decode", "reader_calls", "reader_tokens", "summ_tokens",
           "weighted", "invalid", "timeout", "drops", "parse_fail", "reads_N", "rep_R1", "rep_fuzzy", "rep_R2", "rep_R3", "rep_R4",
           "inv_proposed", "gated", "cards", "read_obs", "reader_errors", "menus", "wall")


def per_episode(runs, agent):
    acc, stat = {}, {}
    for sd, rid in runs.items():
        E, _ = load_eps(rid)
        F = failed_eps(rid)
        stat[sd] = dict(run=rid, n=len(E) + len(F), status=manifest(rid).get("status"), failed=len(F))
        for k, e in E.items():
            acc.setdefault(k, []).append(metrics(e, agent))
        for k in F:
            acc.setdefault(k, []).append({m: (0.0 if m in ("success", "score") else float("nan")) for m in METRICS})
    out = {k: {m: float(np.nanmean([x[m] for x in v])) if any(not np.isnan(x[m]) for x in v) else float("nan") for m in METRICS} for k, v in acc.items()}
    return out, stat


def boot(fn, n, seed=0):
    rng = np.random.default_rng(seed)
    return np.array([fn(rng.integers(0, n, n)) for _ in range(B)])


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, prev = [None] * len(ps), 0.0
    for r, i in enumerate(order):
        v = min(1.0, (len(ps) - r) * ps[i])
        prev = max(prev, v)
        adj[i] = prev
    return adj


def analyse_setting(st, methods):
    ref_name = "full"
    ref, ref_stat = per_episode(methods[ref_name]["seeds"], methods[ref_name].get("agent", "9b"))
    rows, pv = {}, {}
    for m, spec in methods.items():
        cur, stat = per_episode(spec["seeds"], spec.get("agent", "9b"))
        common = sorted(set(cur) & set(ref))
        if not cur:
            rows[m] = dict(status="missing", seeds=stat); continue
        r = dict(seeds=stat, n=len(cur), n_paired=len(common), agent=spec.get("agent", "9b"))
        allk = sorted(cur)
        r["failed"] = int(sum(s_.get("failed", 0) for s_ in stat.values()))
        for k in METRICS:
            v = np.array([cur[e][k] for e in allk])
            r[f"{k}_mean"] = float(np.nanmean(v)) if np.any(~np.isnan(v)) else float("nan")
        vs = np.array([cur[e]["success"] for e in allk]) * 100
        bs = boot(lambda idx: vs[idx].mean(), len(vs))
        r["success_ci"] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
        vsc = np.array([cur[e]["score"] for e in allk])
        bs = boot(lambda idx: vsc[idx].mean(), len(vsc))
        r["score_ci"] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
        if m != ref_name and common:
            a = np.array([cur[e]["success"] for e in common]) * 100; b = np.array([ref[e]["success"] for e in common]) * 100
            d = a - b
            bs = boot(lambda idx: d[idx].mean(), len(d))
            r["succ_diff"] = [float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
            r["ni_lower_95"] = float(np.percentile(bs, 5.0))
            r["non_inferior_2"] = bool(r["ni_lower_95"] > -2.0)
            sa = np.array([cur[e]["score"] for e in common]); sb = np.array([ref[e]["score"] for e in common])
            bs = boot(lambda idx: (sa[idx] - sb[idx]).mean(), len(sa))
            r["score_diff"] = [float((sa - sb).mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
            for k in ("input", "uncached", "decode", "calls", "weighted", "steps"):
                ok = [e for e in common if not (np.isnan(cur[e][k]) or np.isnan(ref[e][k]))]
                x = np.array([cur[e][k] for e in ok]); y = np.array([ref[e][k] for e in ok])
                if y.sum() > 0:
                    bs = boot(lambda idx: x[idx].sum() / max(y[idx].sum(), 1e-9) - 1, len(x))
                    r[f"{k}_rel"] = [float(x.sum() / y.sum() - 1), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
            xa = (np.array([cur[e]["success"] for e in common]) >= 0.5); xb = (np.array([ref[e]["success"] for e in common]) >= 0.5)
            n01, n10 = int(np.sum(~xa & xb)), int(np.sum(xa & ~xb))
            r["mcnemar"] = dict(only_full=n01, only_method=n10, p=float(binomtest(n10, n01 + n10, 0.5).pvalue) if n01 + n10 else 1.0)
            pv[m] = r["mcnemar"]["p"]
        r["read_rate"] = (r["read_obs_mean"] / r["gated_mean"]) if r.get("gated_mean") else None
        rows[m] = r
    adj = holm(list(pv.values()))
    for (m, _), a in zip(pv.items(), adj):
        rows[m]["mcnemar"]["p_holm"] = a
    return rows


def fmt(x, d=1):
    return "n/a" if x is None else f"{x:.{d}f}"


def ci3(t, pct=False):
    if not t:
        return "n/a"
    f = 100 if pct else 1
    return f"{f * t[0]:+.1f} [{f * t[1]:+.1f}, {f * t[2]:+.1f}]"


ORDER = ["full", "mask", "fullR_s1", "fullR_fuzzy", "fulllist", "fullDC", "fullDCo", "itr3", "itr3_noR", "never3", "thresh3", "rand3",
         "llm_read3", "summ3", "maskR", "itr3mask", "itr3_plain", "fullR_s1_nomenu"]


def analyse_table(table):
    runs = json.load(open(os.path.join(ITR, "configs/main", table)))
    R = dict(generated=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), table=table, settings={})
    for st, methods in runs.items():
        if "full" not in methods:
            continue
        methods = {m: methods[m] for m in sorted(methods, key=lambda m: (ORDER.index(m) if m in ORDER else len(ORDER), m))}
        rows = analyse_setting(st, methods)
        for m, spec in methods.items():
            if spec.get("alias_of") and m in rows:
                rows[m]["alias_of"] = spec["alias_of"]
        R["settings"][st] = rows
    return R


def short_report(R, title, path):
    L = [f"# {title} (generated {R['generated']})", "",
         "Success % with 95% bootstrap CI; diff vs Full = paired bootstrap over episodes (10,000 resamples); several seeds: episodes averaged over "
         "seeds first, then bootstrapped. Token/call changes vs Full are ratio-of-sums with paired bootstrap CIs.", "",
         "| setting | method | agent | seeds (runs) | n | success % [95% CI] | diff vs Full [CI] | NI(2) | input tok (k) | input vs Full % | LLM calls vs Full % | weighted vs Full % |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for st, rows in R["settings"].items():
        for m, r in rows.items():
            if r.get("status") == "missing":
                L.append(f"| {st} | {m} | | missing | 0 | | | | | | | |"); continue
            sd = ", ".join(f"{k}: {v['run']} ({v['n']})" for k, v in r["seeds"].items())
            ni = "" if "non_inferior_2" not in r else ("yes" if r["non_inferior_2"] else "no")
            L.append(f"| {st} | {m} | {r['agent']} | {sd} | {r['n']} | {100 * r['success_mean']:.1f} [{r['success_ci'][0]:.1f}, {r['success_ci'][1]:.1f}] | "
                     f"{ci3(r.get('succ_diff'))} | {ni} | {r['input_mean'] / 1000:.1f} | {ci3(r.get('input_rel'), True)} | {ci3(r.get('calls_rel'), True)} | {ci3(r.get('weighted_rel'), True)} |")
    open(path, "w").write("\n".join(L) + "\n")


def write_aggregated(tables):
    with open(os.path.join(ITR, "results/main", "aggregated.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["key", "value"])
        for R, suffix in tables:
            for st, rows in R["settings"].items():
                for m0, r in rows.items():
                    if r.get("status") == "missing":
                        continue
                    m = m0 + suffix
                    write_rows(w, st, m, r)


def write_rows(w, st, m, r):
    tag = "mean" if len(r["seeds"]) > 1 else "s" + list(r["seeds"])[0]
    for k in METRICS:
        w.writerow([f"main.{st}.{m}.{tag}.{k}", r.get(f"{k}_mean")])
    w.writerow([f"main.{st}.{m}.{tag}.n", r["n"]])
    for k in ("success_ci", "score_ci"):
        w.writerow([f"main.{st}.{m}.{tag}.{k}_lo", r[k][0]]); w.writerow([f"main.{st}.{m}.{tag}.{k}_hi", r[k][1]])
    for k in ("succ_diff", "score_diff", "input_rel", "uncached_rel", "decode_rel", "calls_rel", "weighted_rel", "steps_rel"):
        if r.get(k):
            for nm, v in zip(("point", "lo", "hi"), r[k]):
                w.writerow([f"main.{st}.{m}.{tag}.{k}.{nm}", v])
    if r.get("mcnemar"):
        w.writerow([f"main.{st}.{m}.{tag}.mcnemar_p", r["mcnemar"]["p"]]); w.writerow([f"main.{st}.{m}.{tag}.mcnemar_p_holm", r["mcnemar"].get("p_holm")])
        w.writerow([f"main.{st}.{m}.{tag}.non_inferior_2", r.get("non_inferior_2")])
    if r.get("read_rate") is not None:
        w.writerow([f"main.{st}.{m}.{tag}.read_rate", r["read_rate"]])


def main():
    import sys
    if len(sys.argv) > 1:
        R = analyse_table(sys.argv[1]); tag = sys.argv[1].replace("main_runs_", "").replace(".json", "")
        json.dump(R, open(os.path.join(ITR, "results/main", f"main_results_{tag}.json"), "w"), indent=1, default=float)
        short_report(R, f"main main results: {tag}", os.path.join(ITR, "reports/main", f"MAIN_RESULTS_{tag.upper()}.md"))
        return
    R = analyse_table("main_runs.json")
    json.dump(R, open(os.path.join(ITR, "results/main", "main_results.json"), "w"), indent=1, default=float)
    side = []
    for table, suffix, title in (("main_runs_3seeds.json", "", "main main results: 3 seeds, Full vs ITR "),
                                 ("main_runs_4b.json", "_4b", "main main results: Qwen3.5-4B agent, Full vs ITR ")):
        if os.path.exists(os.path.join(ITR, "configs/main", table)):
            Rs = analyse_table(table); tag = table.replace("main_runs_", "").replace(".json", "")
            json.dump(Rs, open(os.path.join(ITR, "results/main", f"main_results_{tag}.json"), "w"), indent=1, default=float)
            short_report(Rs, title, os.path.join(ITR, "reports/main", f"MAIN_RESULTS_{tag.upper()}.md"))
            if suffix == "":
                Rs = dict(Rs, settings={st: {m: r for m, r in rows.items() if r.get("status") != "missing" and len(r["seeds"]) > 1}
                                        for st, rows in Rs["settings"].items()})
            side.append((Rs, suffix, title, tag))
    write_aggregated([(R, "")] + [(Rs, sfx) for Rs, sfx, _, _ in side])
    open(os.path.join(ITR, "results/main", "KEYS.md"), "w").write(KEYS)
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        sts = list(R["settings"])
        fig, axs = plt.subplots(1, len(sts), figsize=(5 * len(sts), 4.2))
        axs = np.atleast_1d(axs)
        rowsc = []
        for ax, st in zip(axs, sts):
            for m, r in R["settings"][st].items():
                if r.get("status") == "missing":
                    continue
                x, y = r["input_mean"] / 1000, r["success_mean"] * 100
                lo, hi = r["success_ci"]
                ax.errorbar([x], [y], yerr=[[y - lo], [hi - y]], fmt="o", capsize=3)
                ax.annotate(m, (x, y), fontsize=7)
                rowsc.append(dict(setting=st, method=m, input_k=x, success=y, success_lo=lo, success_hi=hi, calls=r["calls_mean"]))
            ax.set_title(st); ax.set_xlabel("agent input tokens / episode (k)"); ax.set_ylabel("success %")
        fig.tight_layout(); fig.savefig(os.path.join(ITR, "results/main", "fig_tokens_vs_success.png"), dpi=150)
        with open(os.path.join(ITR, "results/main", "fig_tokens_vs_success.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rowsc[0])); w.writeheader(); w.writerows(rowsc)
    except Exception as e:
        print("figure failed", e)
    L = [f"# main main results (generated {R['generated']})", "",
         "Scope (): alf, sciw, webhtml; WebShop-text (web) was dropped from the main run (dev results: supplement_web_dev.md). "
         "Test sets: alf 134 unseen games, sciw 149 (easy, 60 steps), webhtml the first 500 WebShop test goals with raw-HTML observations. "
         "alf: ITR = Full by definition (repair off by the repair rule; gate inactive under the length rule), shown as an alias row. "
         "Success % with 95% bootstrap CI; diff vs Full = paired bootstrap over episodes (10,000 resamples); NI = one-sided non-inferiority at "
         "delta = 2 points; McNemar exact p, Holm-corrected within a setting. Costs per episode; token/call changes vs Full are ratio-of-sums "
         "with paired bootstrap CIs. Weighted tokens = agent input + decode + (reader + summariser tokens) x 1.88B/8.95B. Several seeds: "
         "episodes averaged over seeds first.", ""]
    for st, rows in R["settings"].items():
        L += [f"## {st}", "", "| method | seeds | n | success % [95% CI] | score | success diff vs Full [CI] | NI(2) | McNemar p (Holm) | input tok (k) | vs Full | uncached (k) | decode | LLM calls | vs Full | steps | invalid cmds | repairs R1/fz/R2/R3/R4 | reader tok (k) | weighted (k) | vs Full | read rate | timeouts | crashed (counted as failures) |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for m, r in rows.items():
            if r.get("status") == "missing":
                L.append(f"| {m} | - | 0 | missing |" + " |" * 19); continue
            mc = r.get("mcnemar") or {}
            mcs = "" if not mc else f"{mc.get('p', 1):.3g} ({mc.get('p_holm', 1):.3g})"
            ni = "" if "non_inferior_2" not in r else ("yes" if r["non_inferior_2"] else "no")
            rr = "" if r.get("read_rate") is None else f"{100 * r['read_rate']:.0f}%"
            reps = f"{r['rep_R1_mean']:.1f}/{r['rep_fuzzy_mean']:.1f}/{r['rep_R2_mean']:.1f}/{r['rep_R3_mean']:.1f}/{r['rep_R4_mean']:.1f}"
            L.append(f"| {m}{' (= ' + r['alias_of'] + ')' if r.get('alias_of') else ''} | {','.join(r['seeds'])} | {r['n']} | {100 * r['success_mean']:.1f} [{r['success_ci'][0]:.1f}, {r['success_ci'][1]:.1f}] | {r['score_mean']:.1f} | "
                     f"{ci3(r.get('succ_diff'))} | {ni} | {mcs} | {r['input_mean'] / 1000:.1f} | {ci3(r.get('input_rel'), True)} | {r['uncached_mean'] / 1000:.1f} | "
                     f"{r['decode_mean']:.0f} | {r['calls_mean']:.1f} | {ci3(r.get('calls_rel'), True)} | {r['steps_mean']:.1f} | {r['invalid_mean']:.1f} | {reps} | "
                     f"{r['reader_tokens_mean'] / 1000:.1f} | {r['weighted_mean'] / 1000:.1f} | {ci3(r.get('weighted_rel'), True)} | {rr} | {r['timeout_mean'] * 100:.0f}% | {r.get('failed', 0)} |")
        L.append("")
    meths = sorted({m for rows in R["settings"].values() for m, r in rows.items() if r.get("succ_diff") and not r.get("alias_of")},
                   key=lambda m: (ORDER.index(m) if m in ORDER else len(ORDER), m))
    L += ["## Pooled tokens vs success (mean over the settings where the method ran)", "",
          "| method | settings | mean success diff vs Full (points) | mean input-token change vs Full % | mean LLM-call change vs Full % | mean weighted-token change vs Full % |",
          "|---|---|---|---|---|---|"]
    for m in meths:
        rr = [(st, rows[m]) for st, rows in R["settings"].items() if m in rows and rows[m].get("succ_diff") and not rows[m].get("alias_of")]
        mean = lambda k, f=1: np.mean([f * r[k][0] for _, r in rr if r.get(k)]) if any(r.get(k) for _, r in rr) else float("nan")
        L.append(f"| {m} | {', '.join(st for st, _ in rr)} | {mean('succ_diff'):+.1f} | {mean('input_rel', 100):+.1f} | {mean('calls_rel', 100):+.1f} | {mean('weighted_rel', 100):+.1f} |")
    L += ["", "Side tables: main_results_3seeds.md (seeds 0-2, Full vs ITR) and main_results_4b.md (Qwen3.5-4B agent).", "",
          "![tokens vs success](../results/main/fig_tokens_vs_success.png)", ""]
    open(os.path.join(ITR, "reports/main", "main_results.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L[:6]))


KEYS = """# results/main/aggregated.csv keys

Format: `main.<setting>.<method>.<seed|mean>.<metric>`; one value per row (CSV columns key,value).
- setting: alf | sciw | webhtml (web dropped from the main run by ). method: run-table name (configs/main/main_runs.json), e.g. full, fullR_s1, fullR_fuzzy, itr3, itr3_noR, never3,
  thresh3, rand3, llm_read3, summ3, mask, fulllist, *_4b (Qwen3.5-4B agent). seed tag: s0 / s1 / s2 for a single seed, `mean` when several
  seeds were averaged per episode.
- per-episode means: success (0-1), score, steps, calls (LLM calls), input (agent input tokens), cached, uncached, decode, reader_calls,
  reader_tokens, summ_tokens, weighted (weighted total tokens), invalid (invalid commands executed), timeout (share of step-limit
  terminations), drops (context drops), parse_fail, reads_N (read(N) calls), rep_R1 / rep_fuzzy / rep_R2 / rep_R3 / rep_R4 (repairs per
  rung), inv_proposed (invalid commands proposed by the LLM before repair), gated (observations above L0), cards (shown as cards),
  read_obs (gated observations read), reader_errors, menus (ScienceWorld ambiguity menus), wall (seconds, throughput mode).
- n: episodes; success_ci_lo/hi, score_ci_lo/hi: 95% bootstrap CI of the mean.
- vs Full (paired episodes): succ_diff.{point,lo,hi} (points), score_diff.*, input_rel / uncached_rel / decode_rel / calls_rel / weighted_rel /
  steps_rel .{point,lo,hi} (ratio of sums - 1), mcnemar_p, mcnemar_p_holm, non_inferior_2 (True/False), read_rate (gated observations read).
"""

if __name__ == "__main__":
    main()
