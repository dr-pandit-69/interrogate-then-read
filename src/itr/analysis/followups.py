import csv, json, os, sys, time
import numpy as np
from scipy.stats import binomtest
from itr.common import ITR
from itr.analysis.compare import load_eps, manifest, metrics, boot_mean_diff, boot_rel

ROWS = [("E1", "lexrand", "webhtml_test_lexrand_s0", [("rand", "webhtml_test_rand3_s0")]),
        ("E2", "lengate", "webhtml_test_lengate_s0", [("itr", "webhtml_test_itr3_s0")]),
        ("E2b", "shortfirst", "webhtml_test_shortfirst_s0", [("itr", "webhtml_test_itr3_s0"), ("rand", "webhtml_test_rand3_s0")]),
        ("E3", "summ200", "webhtml_test_summ200_s0", [("summ", "webhtml_test_summ3_s0"), ("full", "webhtml_test_full_s0")])]
_CACHE = {}


def eps_of(run):
    if run not in _CACHE:
        _CACHE[run] = load_eps(run)[0]
    return _CACHE[run]


def cmp(run_m, run_ref, keep=None):
    M, F = eps_of(run_m), eps_of(run_ref)
    common = sorted(set(M) & set(F) & (set(keep) if keep is not None else set(M)))
    out = dict(run=run_m, ref=run_ref, n=len(common))
    if not common:
        return out
    mm = {k: metrics(M[k]) for k in common}; ff = {k: metrics(F[k]) for k in common}
    for key in ("success", "input", "calls", "steps"):
        out[f"{key}_m"] = float(np.mean([mm[k][key] for k in common])); out[f"{key}_ref"] = float(np.mean([ff[k][key] for k in common]))
    out["succ_diff"] = list(boot_mean_diff([mm[k]["success"] * 100 for k in common], [ff[k]["success"] * 100 for k in common]))
    out["input_rel"] = list(boot_rel([mm[k]["input"] for k in common], [ff[k]["input"] for k in common]))
    for side, d in (("m", mm), ("ref", ff)):
        g = sum(d[k]["gated"] for k in common)
        out[f"read_rate_{side}"] = (sum(d[k]["read_obs"] for k in common) / g) if g else None
    a = [bool(mm[k]["success"]) for k in common]; b = [bool(ff[k]["success"]) for k in common]
    on, orf = sum(1 for x, y in zip(a, b) if x and not y), sum(1 for x, y in zip(a, b) if y and not x)
    out["mcnemar"] = dict(only_new=on, only_ref=orf, p=float(binomtest(on, on + orf, 0.5).pvalue) if on + orf else 1.0)
    return out


def main():
    out = dict(generated=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), rows={})
    sub = json.load(open(os.path.join(ITR, "configs/extended/followup_subset_webhtml.json")))
    for exp, tag, run, refs in ROWS:
        m = manifest(run)
        if not m:
            out["rows"][exp] = dict(tag=tag, run=run, status="not run"); continue
        E = eps_of(run)
        fd = os.path.join(ITR, "runs/extended", run, "failed")
        r = dict(tag=tag, run=run, status=m.get("status"), n_planned=m.get("n_episodes"), n_done=len(E), subset_done=len(set(E) & set(sub)),
                 failed=len(os.listdir(fd)) if os.path.isdir(fd) else 0, cfg=m.get("cfg"), subset={}, allgoals={})
        reader_calls = sum(e.get("reader_calls", 0) for e in E.values())
        reader_err = sum(e.get("itr_reader_errors", 0) + e.get("itr_repair_reader_errors", 0) for e in E.values())
        r.update(reader_calls=reader_calls, reader_errors=reader_err)
        for name, ref in refs:
            r["subset"][name] = cmp(run, ref, keep=sub)
            if len(E) > len(set(E) & set(sub)):
                r["allgoals"][name] = cmp(run, ref)
        out["rows"][exp] = r
    lg = os.path.join(ITR, "results/extended/review_lengate.json")
    if os.path.exists(lg) and "E2" in out["rows"]:
        L = json.load(open(lg))
        out["rows"]["E2"]["gate_auroc"] = dict(lengate=L["lengate"]["oof_auroc"], lengate_ci=L["lengate"]["oof_auroc_ci"], full=L["full"]["oof_auroc"],
                                               full_ci=L["full"]["oof_auroc_ci"], theta=L["lengate"]["theta60"], C=L["lengate"]["C"])
    tf = os.path.join(ITR, "results/extended/review_shortfirst_tau.json")
    if os.path.exists(tf) and "E2b" in out["rows"]:
        T = json.load(open(tf))
        out["rows"]["E2b"]["tau"] = dict(tau=T["tau"], n=T["n"], dev_run=T["run"], dev_read_rate=T["realised_read_rate"], share_below=T["share_below"])
    json.dump(out, open(os.path.join(ITR, "results/extended/review_experiments.json"), "w"), indent=1, default=float)
    write_md(out, sub)
    if "--keys" in sys.argv:
        write_keys(out)
    if "--assemble" in sys.argv:
        assemble()
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk in ("status", "n_done", "subset_done", "failed", "reader_errors", "reader_calls")}
                      for k, v in out["rows"].items()}))


def ci(t, pct=False):
    if not t or t[0] is None or (isinstance(t[0], float) and np.isnan(t[0])):
        return "-"
    f = (lambda x: f"{100 * x:+.1f}%") if pct else (lambda x: f"{x:+.1f}")
    return f"{f(t[0])} [{f(t[1])}, {f(t[2])}]"


def rate(x):
    return "-" if x is None else f"{100 * x:.0f}%"


def line(exp, r, name, c, scope):
    if not c.get("n"):
        return f"| {exp} | {r['tag']} | {scope} | - | - | {name} | - | - | - | - | - | - |"
    mc = c["mcnemar"]
    part = "" if (r["status"] == "done" or (scope == "subset" and r["subset_done"] >= 200)) else " (partial)"
    return (f"| {exp} | {r['tag']} | {scope}{part} | {c['n']} | {100 * c['success_m']:.1f} | {name} | {100 * c['success_ref']:.1f} | {ci(c['succ_diff'])} | "
            f"{mc['p']:.3g} ({mc['only_new']} / {mc['only_ref']}) | {c['input_m'] / 1000:.1f} / {c['input_ref'] / 1000:.1f} | {ci(c['input_rel'], True)} | "
            f"{rate(c.get('read_rate_m'))} / {rate(c.get('read_rate_ref'))} |")


def write_md(out, sub):
    L = ["## E. Review experiments (WebShop-HTML test, seed 0; paired on the same goals)", "",
         f"Pre-registered subset: configs/extended/followup_subset_webhtml.json ({len(sub)} goals; numpy default_rng(0) permutation of the sorted 500 ids, "
         "first 200; sha256 in decision log). cards without typed answers, length/page-type gate and short-first rule ran the subset first and then continued in the same permutation order (one-time "
         "500-goal switch at 09:54Z for cards without typed answers/length/page-type gate; R- for short-first rule); the subset is the primary comparison and 'all completed goals' is secondary. "
         "Comparison rows are the existing seed-0 rows restricted to the same goals (not re-run). Difference: paired bootstrap 95% CI in "
         "points; McNemar: exact, on discordant pairs (new-only / comparison-only); input: mean agent input tokens per episode and the ratio of "
         "sums - 1 [CI]; read rate: read observations / gated observations.", "",
         "| exp | row | goals | n | success % | vs | comparison success % | diff [95% CI] | McNemar p (new / ref only) | input (k) new / ref | input vs ref [CI] | read rate new / ref |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for exp, r in out["rows"].items():
        if r.get("status") == "not run":
            L.append(f"| {exp} | {r['tag']} | not run | - | - | - | - | - | - | - | - | - |"); continue
        for name, c in r["subset"].items():
            L.append(line(exp, r, name, c, "subset"))
        for name, c in r["allgoals"].items():
            L.append(line(exp, r, name, c, "all completed"))
    L += ["", "**E1b** (optional: deterministic cards + Never, vs the never row) was **not run**: the user decided at about 10:45Z that no "
              "further experiments start (decision log)."]
    g = (out["rows"].get("E2") or {}).get("gate_auroc")
    if g:
        L += ["", f"**length/page-type gate gate** (logL + page type; C {g['C']}; theta {g['theta']:.4f} = 40th percentile of its own out-of-fold scores): out-of-fold "
                  f"AUROC {g['lengate']:.3f} [{g['lengate_ci'][0]:.3f}, {g['lengate_ci'][1]:.3f}] vs the full frozen gate {g['full']:.3f} "
                  f"[{g['full_ci'][0]:.3f}, {g['full_ci'][1]:.3f}] (same 209 training pairs, same code). At test time its scores lay in "
                  "0.547-0.621, all above theta, so it read every gated (carded) observation: length/page-type gate is not a matched-budget comparison (hence short-first rule)."]
    t = (out["rows"].get("E2b") or {}).get("tau")
    if t:
        L += ["", f"**short-first rule short-first rule**: READ iff L < tau = {t['tau']:.3f} tokens = the 64.7th percentile of L over the "
                  f"{t['n']} non-forced controller-decided carded observations of the development run {os.path.basename(t['dev_run'])} (realised "
                  f"read rate {t['dev_read_rate']:.4f}, the Rand rate; {100 * t['share_below']:.1f}% of them are shorter than tau). Fixed before the "
                  "row started; no test data used."]
    for exp, r in out["rows"].items():
        if r.get("cfg"):
            L += ["", f"**{exp} ({r['tag']}, {r['run']}):** status {r['status']}; goals done {r['n_done']}/{r.get('n_planned')} (subset "
                      f"{r['subset_done']}/200); failed {r['failed']}; reader errors {r['reader_errors']}/{r['reader_calls']} calls; cfg "
                      f"`{json.dumps(r['cfg'])}`."]
    open(os.path.join(ITR, "reports/extended/.review_E.md"), "w").write("\n".join(L) + "\n")


def write_keys(out):
    p = os.path.join(ITR, "results/extended/aggregated.csv")
    rows = list(csv.reader(open(p)))
    tags = ("lexrand", "lexnever", "lengate", "shortfirst", "summ200", "rand_sub", "never_sub", "itr_sub", "summ_sub", "full_sub")
    keep = [x for x in rows if not (x and any(x[0].startswith(f"itr.webhtml.{t}.") for t in tags))]
    new, subs = [], {}
    for exp, r in out["rows"].items():
        if not r.get("subset"):
            continue
        base = f"itr.webhtml.{r['tag']}.s0"
        for i, (name, c) in enumerate(r["subset"].items()):
            if not c.get("n"):
                continue
            sfx = "" if i == 0 else f".vs_{name}"
            if i == 0:
                new += [(f"{base}.success", c["success_m"]), (f"{base}.n", c["n"]), (f"{base}.complete", r["subset_done"] >= 200 and not r["failed"]),
                        (f"{base}.read_rate", c.get("read_rate_m")), (f"{base}.input", c["input_m"]), (f"{base}.failed", r["failed"]),
                        (f"{base}.compared_with", name), (f"{base}.reader_errors", r["reader_errors"]), (f"{base}.reader_calls", r["reader_calls"])]
            new += [(f"{base}.succ_diff{sfx}.{k}", v) for k, v in zip(("point", "lo", "hi"), c["succ_diff"])]
            new += [(f"{base}.input_rel{sfx}.{k}", v) for k, v in zip(("point", "lo", "hi"), c["input_rel"])]
            new.append((f"{base}.mcnemar_p{sfx}", c["mcnemar"]["p"]))
            subs[name] = c
        for i, (name, c) in enumerate(r["allgoals"].items()):
            if not c.get("n"):
                continue
            b2 = f"{base}.allgoals" + ("" if i == 0 else f".vs_{name}")
            new += [(f"{b2}.n", c["n"]), (f"{b2}.success", c["success_m"]), (f"{b2}.complete", r["status"] == "done"), (f"{b2}.read_rate", c.get("read_rate_m"))]
            new += [(f"{b2}.succ_diff.{k}", v) for k, v in zip(("point", "lo", "hi"), c["succ_diff"])]
            new += [(f"{b2}.input_rel.{k}", v) for k, v in zip(("point", "lo", "hi"), c["input_rel"])]
            new.append((f"{b2}.mcnemar_p", c["mcnemar"]["p"]))
    for name, c in subs.items():
        sb = f"itr.webhtml.{name}_sub.s0"
        new += [(f"{sb}.success", c["success_ref"]), (f"{sb}.n", c["n"]), (f"{sb}.input", c["input_ref"]), (f"{sb}.read_rate", c.get("read_rate_ref")),
                (f"{sb}.complete", True)]
    with open(p, "w", newline="") as f:
        w = csv.writer(f)
        for x in keep:
            w.writerow(x)
        for k, v in new:
            w.writerow([k, v])


def assemble():
    parts = ["# extended review experiments (the run specification, with", "",
             f"Generated {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}. Main agent Qwen3.5-9B (rev c2022362, frozen server settings), reader "
             "Decider-2B, WebShop-HTML  cards, ladder on. Nothing was tuned on test data; every setting was fixed in reports/extended/decision log.md "
             "before its row started. Rows or goal sets marked partial are partial. Operational incidents of this phase: ERRORS_AND_FIXES an incident.", ""]
    for f in (".review_summary.md", ".review_E.md", ".review_A1.md", ".review_A2_A4.md"):
        fp = os.path.join(ITR, "reports/extended", f)
        txt = open(fp).read() if os.path.exists(fp) else f"({f[1:-3]}: not available)"
        parts += ["\n".join(("*" + l[2:].strip() + "*") if l.startswith("# ") else l for l in txt.splitlines()), ""]
    open(os.path.join(ITR, "reports/extended/review_experiments.md"), "w").write("\n".join(parts))


if __name__ == "__main__":
    main()
