import csv, gzip, json, os, re, time, zipfile
import numpy as np
from itr.common import ITR
from itr.analysis.compare import load_eps, failed_eps

OUT = os.path.join(ITR, "results/extended")
ITR_RUNS = {"webhtml": ("webhtml_test_itr3_s0", "webhtml_test_full_s0"), "sciw": ("sciw_test_itr3_s0", "scienceworld_test_full_s0")}
BINS = [0, 250, 500, 1000, 2000, 4000, 8000, 10 ** 9]


def boot_auc(y, s, grp, B=2000, seed=0):
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(seed)
    ug = np.array(sorted(set(grp))); gi = {g: np.where(grp == g)[0] for g in ug}
    vals = []
    for _ in range(B):
        idx = np.concatenate([gi[g] for g in rng.choice(ug, len(ug))])
        if len(set(y[idx])) == 2:
            vals.append(roc_auc_score(y[idx], s[idx]))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))] if vals else None


def gate_aurocs():
    out = {}
    G = json.load(open(os.path.join(OUT, "gate_extended.json")))["settings"]
    for st, r in G.items():
        wc, bs = r.get("with_confidence", {}), r.get("base", {})
        out[st] = dict(reader="decider-2b", gated=r.get("gated"), auroc=wc.get("auroc"), ci=wc.get("auroc_ci"), auroc_base=bs.get("auroc"),
                       auroc_thresh=r.get("auroc_thresh"), auroc_length=r.get("auroc_length"), divergence=r.get("div_gated"))
    p3 = os.path.join(ITR, "results/main", "p4.json")
    if os.path.exists(p3):
        P4 = json.load(open(p3)).get("settings", {})
        for st in ("webhtml", "sciw"):
            r = P4.get(st) or {}
            out[st] = dict(reader="decider-2b (main gate training)", gated=r.get("gated"), auroc=r.get("auroc"), ci=r.get("auroc_ci"),
                           auroc_conf=r.get("auroc_with_confidence"), auroc_thresh=r.get("auroc_thresh"), divergence=r.get("div_gated"))
    return out


def gated_steps(run):
    E, S = load_eps(run, steps=True)
    return E, S


def length_bins(st, run):
    E, S = gated_steps(run)
    rows = {}
    for steps in S.values():
        for s in steps:
            if s.get("decision") not in ("read", "skip") or not s.get("L"):
                continue
            L = s["L"]; b = next(i for i in range(len(BINS) - 1) if BINS[i] <= L < BINS[i + 1])
            r = rows.setdefault(b, dict(n=0, read=0, L=0, saved=0, forced=0))
            r["n"] += 1; r["L"] += L; r["forced"] += int(bool(s.get("forced")))
            if s["decision"] == "read":
                r["read"] += 1
            else:
                r["saved"] += max(0, L - (s.get("card_len") or 0))
    out = []
    for b in sorted(rows):
        r = rows[b]
        out.append(dict(setting=st, bin=f"{BINS[b]}-{BINS[b + 1] if BINS[b + 1] < 10 ** 9 else 'inf'}", n=r["n"], read_rate=r["read"] / r["n"],
                        forced=r["forced"], mean_L=r["L"] / r["n"], saved_share=r["saved"] / max(r["L"], 1)))
    return out


def forced_and_discarded(st, run):
    E, S = gated_steps(run)
    forced, n_dec, disc_calls, disc_in, disc_unc, all_in = {}, 0, 0, 0, 0, 0
    for eid, steps in S.items():
        all_in += E[eid].get("prompt_tokens", 0)
        for s in steps:
            if s.get("forced"):
                forced[s["forced"]] = forced.get(s["forced"], 0) + 1
            if s.get("p_hat") is not None:
                n_dec += 1
            calls = s.get("agent_calls") or []
            if s.get("decision") == "read" and any(c.get("role") == "card_view" for c in calls):
                for c in calls:
                    if c.get("role") == "card_view":
                        disc_calls += 1; disc_in += c.get("prompt_tokens") or 0
                        disc_unc += (c.get("prompt_tokens") or 0) - (c.get("cached_tokens") or 0)
    return dict(setting=st, run=run, forced=forced, controller_decisions=n_dec, discarded_card_view_calls=disc_calls,
                discarded_input_tokens=disc_in, discarded_uncached_tokens=disc_unc, discarded_share_of_input=disc_in / max(all_in, 1))


def repair_precision(st, run):
    E, S = gated_steps(run)
    rungs = {}
    for eid, steps in S.items():
        for i, s in enumerate(steps):
            rep = s.get("repair")
            if not isinstance(rep, dict) or not rep.get("rung"):
                continue
            nxt = steps[i + 1] if i + 1 < len(steps) else None
            valid = not (nxt or {}).get("prev_invalid", False) if nxt else None
            r = rungs.setdefault(rep["rung"], dict(n=0, valid=0, unknown=0, success=0))
            r["n"] += 1; r["success"] += int(bool(E[eid].get("success")))
            if valid is None:
                r["unknown"] += 1
            else:
                r["valid"] += int(valid)
    return {k: dict(v, valid_rate=v["valid"] / max(v["n"] - v["unknown"], 1), episode_success_rate=v["success"] / max(v["n"], 1)) for k, v in rungs.items()}


def _overlap(a, b):
    ta, tb = set(a.split()), set(b.split())
    return len(ta & tb) / max(min(len(ta), len(tb)), 1)


def harmed(st, itr_run, full_run):
    I, IS = load_eps(itr_run, steps=True); F, _ = load_eps(full_run)
    fi, ff = failed_eps(itr_run), failed_eps(full_run)
    common = (set(I) | set(fi)) & (set(F) | set(ff))
    succ = lambda E, Fd, k: (E[k].get("success") if k in E else False) if k not in Fd else False
    out = dict(harmed=[], rescued=[])
    for k in sorted(common):
        a, b = succ(I, fi, k), succ(F, ff, k)
        if b and not a:
            if k in fi:
                cat = "crash (counted as failure)"
            else:
                e, steps = I[k], IS[k]
                last_dec = next((s for s in reversed(steps) if s.get("decision") in ("read", "skip")), None)
                if e.get("termination") == "step_limit":
                    cat = "step limit"
                elif e.get("invalid_actions", 0) >= 3:
                    cat = "invalid-action loop"
                elif last_dec and last_dec.get("decision") == "skip":
                    cat = "wrong outcome after a card-only (skipped) observation"
                elif last_dec:
                    cat = "wrong outcome after reading"
                else:
                    cat = "other (no gated observation)"
            out["harmed"].append(dict(episode=k, category=cat))
        elif a and not b:
            out["rescued"].append(dict(episode=k))
    cats = {}
    for h in out["harmed"]:
        cats[h["category"]] = cats.get(h["category"], 0) + 1
    out["categories"] = cats
    out["n_common"] = len(common)
    return out


def main():
    R = dict(generated=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    R["gate_auroc"] = gate_aurocs()
    R["length_bins"], R["forced"], R["repair"], R["harmed"] = [], {}, {}, {}
    for st, (ir, fr) in ITR_RUNS.items():
        R["length_bins"] += length_bins(st, ir)
        R["forced"][st] = forced_and_discarded(st, ir)
        R["repair"][st] = repair_precision(st, ir)
        R["harmed"][st] = harmed(st, ir, fr)
    json.dump(R, open(os.path.join(OUT, "analyses.json"), "w"), indent=1, default=str)
    with open(os.path.join(OUT, "analyses_length_bins.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(R["length_bins"][0])); w.writeheader(); w.writerows(R["length_bins"])
    L = [f"# extended analyses (CPU only, existing logs) (generated {R['generated']})", "",
         "Runs: ITR test seed 0 per setting (webhtml/sciw from main), Full seed 0 as the reference. CSV: results/extended/analyses_length_bins.csv; "
         "all numbers: results/extended/analyses.json.", "", "## 1. Gate AUROC (dev pairs; episode-bootstrap 95% CI)", "",
         "| setting (reader) | gated pairs | AUROC [95% CI] | notes |", "|---|---|---|---|"]
    for st, g in R["gate_auroc"].items():
        ci = g.get("ci")
        note = ", ".join(f"{k} {g[k]:.3f}" for k in ("auroc_base", "auroc_conf", "auroc_thresh", "auroc_length", "divergence") if isinstance(g.get(k), float))
        L.append(f"| {st} ({g.get('reader')}) | {g.get('gated')} | {g['auroc']:.3f} [{ci[0]:.3f}, {ci[1]:.3f}] | {note} |" if g.get("auroc") and ci else
                 f"| {st} ({g.get('reader')}) | {g.get('gated')} | n/a | {note} |")
    L += ["", "## 2. Read rate and token savings by observation length (ITR, test seed 0; gated observations)", "",
          "| setting | length bin (tokens) | n | read rate | forced | mean L | saved share of L |", "|---|---|---|---|---|---|---|"]
    for r in R["length_bins"]:
        L.append(f"| {r['setting']} | {r['bin']} | {r['n']} | {100 * r['read_rate']:.0f}% | {r['forced']} | {r['mean_L']:.0f} | {100 * r['saved_share']:.0f}% |")
    L += ["", "## 3. Forced reads and discarded card-view calls (decide-then-verify)", "",
          "| setting | forced reads by reason | controller decisions | discarded card-view calls | their input tokens | uncached | share of all agent input |",
          "|---|---|---|---|---|---|---|"]
    for st, r in R["forced"].items():
        L.append(f"| {st} | {json.dumps(r['forced'])} | {r['controller_decisions']} | {r['discarded_card_view_calls']} | {r['discarded_input_tokens']} | "
                 f"{r['discarded_uncached_tokens']} | {100 * r['discarded_share_of_input']:.1f}% |")
    L += ["", "webhtml/sciw ITR runs without decide-then-verify (main frozen dtv=false), so they discard no card-view calls.", "",
          "## 4. Repair precision (ITR test seed 0)", "", "| setting | rung | n | executed command valid | episode success |", "|---|---|---|---|---|"]
    for st, rr in R["repair"].items():
        for rung, v in sorted(rr.items()):
            L.append(f"| {st} | {rung} | {v['n']} | {100 * v['valid_rate']:.0f}% | {100 * v['episode_success_rate']:.0f}% |")
    L += ["", "Valid = the step after the repaired command is not marked as following an invalid command. R3/R4 execute the agent's own command "
          "and add a list, so their validity is the agent's."]
    L += ["", "## 5. Harmed and rescued episodes (ITR vs Full, seed 0)", "", "| setting | paired episodes | rescued | harmed | harmed by category |",
          "|---|---|---|---|---|"]
    for st, h in R["harmed"].items():
        L.append(f"| {st} | {h['n_common']} | {len(h['rescued'])} | {len(h['harmed'])} | {json.dumps(h['categories'])} |")
    L.append("")
    open(os.path.join(ITR, "reports/extended", "analyses.md"), "w").write("\n".join(L) + "\n")
    print("analyses written")


if __name__ == "__main__":
    main()
