import json, os, sys, time
from itr.common import ITR
from itr.analysis.compare import compare, within_tol, HEADER, row, fmt_ci

A5_ROLE = {"alf": "neutral: reduces to Full (repair off by the repair rule, gate inactive under the length rule); not a failure ()",
           "sciw": "main setting (go criterion)", "webhtml": "main setting (go criterion)",
           "web": "dev only: dropped from the main run by ; reported in the supplement as the short-observation contrast"}
SET = {"alf": ("alfworld_dev_full_s0", "D30"), "sciw": ("scienceworld_dev_full_s0", "D30"), "web": ("webshop_dev_full_s0", "D30"),
       "webhtml": ("webshop_html_full_s0", "F30")}


def better_ref(full, fullR):
    if not fullR:
        return full
    c = compare(fullR, full)
    if not c.get("n"):
        return full
    if c["succ_count_m"] > c["succ_count_ref"] or (c["succ_count_m"] == c["succ_count_ref"] and c["score_m"] > c["score_ref"]):
        return fullR
    return full


def main():
    rmap = json.loads(sys.argv[1]) if len(sys.argv) > 1 else {}
    variant = rmap
    R = dict(generated=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), repair_map=rmap, settings={}, chosen={})
    for st, (full, key) in SET.items():
        tag = rmap.get(st, "off")
        fullR = None if tag == "off" else (f"{st}_{key}_{tag}_s0" if st != "webhtml" else "webhtml_F30_fullR_s0p5")
        ref = better_ref(full, fullR)
        arms = {}
        if st == "alf":
            names = {"ITR (= Full+R on alf)": fullR} if fullR else {"ITR (= Full on alf: repair off, gate inactive)": full}
        else:
            names = {f"ITR r{r}": f"{st}_{key}_itr3r{r}_s0p5" for r in ("0", "30", "60")}
            names.update({"Thresh r0 (= ITR r0 run)": f"{st}_{key}_itr3r0_s0p5", "Thresh r30": f"{st}_{key}_thresh3r30_s0p5",
                          "Thresh r60": f"{st}_{key}_thresh3r60_s0p5", "Never": f"{st}_{key}_never3_s0p5", "Rand (ITR's rate)": f"{st}_{key}_rand3_s0p5"})
            if st == "webhtml":
                names.update({"ITR+Mask(w=1) r30": "webhtml_F30_itr3maskr30_s0p5", "ITR+Mask(w=1) r60": "webhtml_F30_itr3maskr60_s0p5",
                              "Full+R (F30)": fullR, "Mask(w=1) (baseline to beat)": "webhtml_F30_mask1_s0"})
        for lab, run in names.items():
            if not run:
                continue
            c = compare(run, full)
            if not c.get("n"):
                continue
            ct = compare(run, ref) if ref != full else c
            c.update(ref=ref, within_tol=within_tol(ct) if ct.get("n") else False,
                     saves=(c["input_rel"][0] <= -0.10 or c["calls_rel"][0] <= -0.10),
                     html_rule=(st != "webhtml" or c["input_m"] <= 0.6 * c["input_ref"]))
            c["pass_"] = bool(c["within_tol"] and c["saves"] and c["html_rule"])
            arms[lab] = c
        ch = {}

        def pick(prefix):
            cands = [(lab, c) for lab, c in arms.items() if lab.startswith(prefix) and c["within_tol"]]
            if not cands:
                return None
            return min(cands, key=lambda t: (t[1]["input_m"], -t[1]["success_m"]))[0]
        if st != "alf":
            it = pick("ITR r"); tr = pick("Thresh r")
            ch = dict(itr=it, itr_rate=(it.split("r")[-1] if it else None), thresh=tr)
            if not it:
                ch.update(itr="ITR r60", itr_rate="60", note="no ITR read rate within tolerance; the 60% point is kept")
            if st == "webhtml":
                im = pick("ITR+Mask")
                plain = arms.get(ch["itr"])
                ch["itr3mask"] = im
                ch["webhtml_main"] = "itr3mask" if (im and plain and arms[im]["input_m"] < plain["input_m"]) else "itr3"
                if ch["webhtml_main"] == "itr3mask":
                    ch["itr_rate"] = im.split("r")[-1]
        else:
            ch = dict(itr=list(names)[0] if names else None)
        main_lab = ch.get("itr3mask") if ch.get("webhtml_main") == "itr3mask" else ch.get("itr")
        R["settings"][st] = dict(ref=ref, arms=arms, itr_pass=bool(arms.get(main_lab, {}).get("pass_")), main_arm=main_lab,
                                 a5_role=A5_ROLE[st])
        R["chosen"][st] = ch
    R["itr_pass_settings"] = [st for st, v in R["settings"].items() if v["itr_pass"]]
    R["go_a5"] = all(R["settings"].get(st, {}).get("itr_pass") for st in ("sciw", "webhtml"))
    json.dump(R, open(os.path.join(ITR, "results/main", "p5.json"), "w"), indent=1, default=float)
    L = [f"# ITR in closed loop, operating points chosen in closed loop () (generated {R['generated']})", "", "## Bottom line", ""]
    for st, v in R["settings"].items():
        c = v["arms"].get(v["main_arm"] or "")
        if c:
            verdict = "NEUTRAL (= Full)" if st == "alf" else ("PASS" if c["pass_"] else "FAIL")
            L.append(f"- **{st}** ITR ({v['main_arm']}): {c['succ_count_m']}/{c['n']} successes vs Full {c['succ_count_ref']}; input {fmt_ci(c['input_rel'], True)}%, "
                     f"calls {fmt_ci(c['calls_rel'], True)}%; tolerance vs {v['ref']} -> {verdict}" + (" [dev only; dropped from the main run by ]" if st == "web" else "") + ".")
    L.append(f"- ** go criterion (ITR passes read-rate selection on sciw and webhtml): {'MET' if R['go_a5'] else 'NOT MET'}.** alf is neutral (ITR = Full); web is a dev-only "
             f"contrast. Per-setting repair (the repair rule): {json.dumps(rmap)}.")
    w = R["settings"].get("webhtml", {}).get("arms", {})
    mk = w.get("Mask(w=1) (baseline to beat)")
    if mk:
        L.append(f"- webhtml baseline Mask(w=1): {mk['succ_count_m']}/{mk['n']} successes at {mk['input_m'] / 1000:.1f}k input tokens; webhtml main configuration: "
                 f"{R['chosen'].get('webhtml', {}).get('webhtml_main')}.")
    L += ["", "Choice rule (the read-rate rule): cheapest candidate (agent input tokens) within tolerance (at most 1 fewer success per 30, score at most 3 lower) of the better "
          "of Full and Full+R on the same episodes; tie -> higher success. Deltas below are vs Full.", ""]
    for st, v in R["settings"].items():
        L += [f"## {st} (tolerance reference: {v['ref']}; chosen: {json.dumps(R['chosen'].get(st))})", "", f"Role under : {v['a5_role']}.", "", HEADER]
        for lab, c in v["arms"].items():
            L.append(row(lab, c))
        L.append("")
        for lab, c in v["arms"].items():
            rr = "n/a" if c.get("read_rate") is None else f"{100 * c['read_rate']:.0f}%"
            L.append(f"- {lab}: within tolerance={c['within_tol']}; saves >= 10%={c['saves']}; 0.6x rule={c['html_rule']}; realised read rate {rr}; "
                     f"input {c['input_m'] / 1000:.1f}k (Full {c['input_ref'] / 1000:.1f}k); uncached {fmt_ci(c['uncached_rel'], True)}%; reader errors {c['reader_errors_sum']}"
                     f" -> {'PASS' if c['pass_'] else 'fail'}")
        L.append("")
    open(os.path.join(ITR, "reports/main", "p5_itr_v3_dev.md"), "w").write("\n".join(L) + "\n")
    from itr.analysis.compare import append_notes as _an
    _an(os.path.join(ITR, "reports/main", "p5_itr_v3_dev.md"))
    print("\n".join(L[:10]))


if __name__ == "__main__":
    main()
