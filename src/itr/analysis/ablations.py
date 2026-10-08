import csv, json, os, time
from itr.common import ITR
from itr.analysis.compare import compare

PAIRS = {
    "webhtml": ("webhtml_test_itr3_s0", {"-repair (ITR-R)": "webhtml_test_itr3_noR_s0", "-gate (Never+R)": "webhtml_test_never3_s0",
                                         "Rand+R": "webhtml_test_rand3_s0", "Thresh+R": "webhtml_test_thresh3_s0", "Length gate": "webhtml_test_length_s0",
                                         "LLM-Read+R": "webhtml_test_llm_read3_s0", "Mask+R": "webhtml_test_maskR_s0"}),
    "sciw": ("sciw_test_itr3_s0", {"-repair (ITR-R)": "sciw_test_itr3_noR_s0", "-gate (Never+R)": "sciw_test_never3_s0", "Rand+R": "sciw_test_rand3_s0",
                                   "Thresh+R": "sciw_test_thresh3_s0", "LLM-Read+R": "sciw_test_llm_read3_s0", "Mask+R": "sciw_test_maskR_s0"}),
}
for b in ("fever", "toolqa", "hotpotqa"):
    PAIRS[b] = (f"{b}_test_itr4_s0", {"-repair (ITR-R)": f"{b}_test_itr4noR_s0", "-gate (Never+R)": f"{b}_test_neverR_s0", "Rand+R": f"{b}_test_randR_s0",
                                      "Thresh+R": f"{b}_test_threshR_s0", "Length gate": f"{b}_test_length_s0", "LLM-Read+R": f"{b}_test_llmreadR_s0",
                                      "Mask+R": f"{b}_test_maskR_s0", "Self-Reader": f"{b}_test_itr4self_s0", "Lexical cards+R (repair pilot)": f"{b}_test_lexR_s0"})
PAIRS["fever"][1].update({"Reader Decider-4B": "fever_test_itr4dec4b_s0", "Reader Laya": "fever_test_itr4laya_s0"})
PAIRS["fever (4B agent: ITR vs Full)"] = ("fever_test_full_4b_s0", {"ITR (4B agent)": "fever_test_itr4_4b_s0"})
PAIRS["webtext reference (repair pilot): webhtml rows vs Full on WebShop-text, same 500 goals"] = ("web_test_full_s0", {"ITR (webhtml)": "webhtml_test_itr3_s0",
                                                                                                         "Full (webhtml)": "webhtml_test_full_s0"})
PAIRS["webhtml (4B agent: ITR vs Full)"] = ("webhtml_test_full_4b_s0", {"ITR (4B agent)": "webhtml_test_itr3_4b_s0"})
PAIRS["medagent (; ITR = r0, forced reads only)"] = ("medagent_test_itr4_s0", {
    "-gate (Never+R)": "medagent_test_neverR_s0", "Thresh+R (r60)": "medagent_test_threshR_s0", "LLM-Read+R": "medagent_test_llmreadR_s0",
    "Lexical cards+R": "medagent_test_lexR_s0", "Summ+R": "medagent_test_summR_s0", "Mask (w=1)": "medagent_test_mask1_s0",
    "Full+R": "medagent_test_fullR_s0", "Full": "medagent_test_full_s0"})
CURVES = {"fever": [f"fever_dev_itr4r{r}_s0" for r in ("0", "30", "60")] + [f"fever_dev_thresh4r{r}_s0" for r in ("30", "60")] +
          [f"fever_dev_itr4selfr{r}_s0" for r in ("0", "30", "60")] + [f"fever_dev_itr4{t}r{r}_s0" for t in ("dec4b", "laya") for r in ("0", "30", "60")],
          "toolqa": [f"toolqa_dev_itr4r{r}_s0" for r in ("0", "30", "60")] + [f"toolqa_dev_thresh4r{r}_s0" for r in ("30", "60")] +
          [f"toolqa_dev_itr4selfr{r}_s0" for r in ("0", "30", "60")],
          "hotpotqa": [f"hotpotqa_dev_itr4r{r}_s0" for r in ("0", "30", "60")] + [f"hotpotqa_dev_thresh4r{r}_s0" for r in ("30", "60")] +
          [f"hotpotqa_dev_itr4selfr{r}_s0" for r in ("0", "30", "60")],
          "medagent": [f"medagent_dev_itr4r{r}_s0" for r in ("0", "30", "60")] + ["medagent_dev_thresh4r60_s0"],
          "webhtml": ["webhtml_F30_itr3r0_s0p5", "webhtml_F30_itr3r30_s0p5", "webhtml_F30_itr3r60_s0p5", "webhtml_F30_thresh3r30_s0p5", "webhtml_F30_thresh3r60_s0p5"],
          "sciw": ["sciw_D30_itr3r0_s0p5", "sciw_D30_itr3r30_s0p5", "sciw_D30_itr3r60_s0p5", "sciw_D30_thresh3r30_s0p5", "sciw_D30_thresh3r60_s0p5"]}
DEV_FULL = {"fever": "fever_dev_full_s0", "toolqa": "toolqa_dev_full_s0", "hotpotqa": "hotpotqa_dev_full_s0", "medagent": "medagent_dev_full_s0", "webhtml": "webshop_html_full_s0", "sciw": "scienceworld_dev_full_s0"}


def ci(t, pct=False):
    if not t:
        return "n/a"
    f = 100 if pct else 1
    return f"{f * t[0]:+.1f} [{f * t[1]:+.1f}, {f * t[2]:+.1f}]"


AGENTS = [("qwen9b", "Qwen3.5-9B (main)", {"webhtml": ("webhtml_test_full_s0", "webhtml_test_itr3_s0"), "medagent": ("medagent_test_full_s0", "medagent_test_itr4_s0")}),
          ("qwen4b", "Qwen3.5-4B", {"webhtml": ("webhtml_test_full_4b_s0", "webhtml_test_itr3_4b_s0"), "medagent": ("medagent_test_full_4b_s0", "medagent_test_itr4_4b_s0")})]
for _t, _n in (("llama31", "Llama-3.1-8B"), ("gemma3", "Gemma-3-12B"), ("gemma3_4b", "Gemma-3-4B (fallback)"), ("phi4mini", "Phi-4-mini")):
    AGENTS.append((_t, _n, {"webhtml": (f"webhtml_test_full_{_t}_s0", f"webhtml_test_itr3_{_t}_s0"), "medagent": (f"medagent_test_full_{_t}_s0", f"medagent_test_itr4_{_t}_s0")}))
READERS_MQ = [("Decider-2B (main)", "itr", None), ("Decider-4B", "itr_dec4b", "dec4b"), ("Laya", "itr_laya", "laya"), ("Intern-Decision-4B", "itr_intern", "intern"),
              ("Kev-0.8B", "itr_kev", "kev"), ("Self-Reader (agent)", "itr_self", "self")]


def models_section(R):
    import glob as _g
    fmt = {}
    for f in _g.glob(os.path.join(ITR, "results/extended", "agents_v4a10_*.json")):
        for tag, info in json.load(open(f)).items():
            fmt[tag] = info
    L = ["## Models ()", "", "### Agents x setting: ITR vs Full with the same agent (test seed 0; frozen 9B configurations; Decider-2B reader)", "",
         "| agent | setting | Full success % | ITR success % | ITR - Full (points) [CI] | agent input vs Full % [CI] | LLM calls vs Full % | "
         "format failures / steps (Full; ITR) | context truncations (Full; ITR) | status |", "|---|---|---|---|---|---|---|---|---|---|"]
    R["models"] = {}
    for tag, name, runs in AGENTS:
        info = fmt.get(tag) or {}
        for st, (fr, ir) in runs.items():
            c = compare(ir, fr)
            if not c.get("n"):
                if info.get("skipped") and st == "medagent":
                    L.append(f"| {name} | {st} | - | - | - | - | - | - | - | skipped: {info['skipped']} |")
                continue
            R["models"].setdefault(tag, {})[st] = c
            rs = (info.get("rows") or {})
            fa, ia = rs.get(fr) or {}, rs.get(ir) or {}
            ff = f"{fa.get('format_failures', '-')}/{fa.get('steps', '-')}; {ia.get('format_failures', '-')}/{ia.get('steps', '-')}" if fa else "-"
            tr = f"{fa.get('context_drops', '-')}; {ia.get('context_drops', '-')}" if fa else "-"
            L.append(f"| {name} | {st} | {100 * c['success_ref']:.1f} | {100 * c['success_m']:.1f} | {ci(c['succ_diff'])} | {ci(c['input_rel'], True)} | "
                     f"{ci(c['calls_rel'], True)} | {ff} | {tr} | {c['status']}{'' if c['status'] == 'done' else ' (partial)'} |")
        nv = f"medagent_test_neverR_{tag}_s0"
        c = compare(nv, runs["medagent"][0])
        if c.get("n"):
            L.append(f"| {name} | medagent: Never+R vs Full | {100 * c['success_ref']:.1f} | {100 * c['success_m']:.1f} (Never+R) | {ci(c['succ_diff'])} | "
                     f"{ci(c['input_rel'], True)} | {ci(c['calls_rel'], True)} | - | - | {c['status']} |")
    L += ["", "Context length 32768 tokens for every agent; a chat template that rejects a system role gets the system text merged, unchanged, into the "
          "first user turn (logged per model in results/extended/agents_v4a10_<GPU>.json together with the smoke test and the action-format failure rates).", ""]
    M = J_main()
    FP = json.load(open(os.path.join(ITR, "configs/extended/FROZEN_MEDAGENT.json"))) if os.path.exists(os.path.join(ITR, "configs/extended/FROZEN_MEDAGENT.json")) else {}
    rd = FP.get("readers") or {}
    rows = (M.get("settings") or {}).get("medagent") or {}
    L += ["### Readers on medagent (agent Qwen3.5-9B; each reader's gate retrained on the same dev pairs and its read rate chosen by the read-rate rule on dev)", "",
          "| reader | read-rate choice (dev) | gate AUROC [CI] | test seeds | success % [CI] | diff vs Full [CI] | agent input vs Full % [CI] |", "|---|---|---|---|---|---|---|"]
    for name, key, tag in READERS_MQ:
        r = rows.get(key)
        if not r or r.get("status") == "missing":
            continue
        a2 = "r0 (frozen pilot)" if tag is None else (rd.get(tag, {}).get("medagent", {}).get("choice") or "-")
        g = (FP.get("settings") or {}).get("medagent", {}) if tag is None else rd.get(tag, {}).get("medagent", {})
        au = g.get("gate_auroc"); auci = g.get("gate_auroc_ci")
        aus = f"{au:.2f}" + (f" [{auci[0]:.2f}, {auci[1]:.2f}]" if auci else "") if isinstance(au, float) else "-"
        L.append(f"| {name} | {a2} | {aus} | {','.join(r['seeds'])} | {100 * r['success_mean']:.1f} [{r['success_ci'][0]:.1f}, {r['success_ci'][1]:.1f}] | "
                 f"{ci(r.get('succ_diff'))} | {ci(r.get('input_rel'), True)} |")
    for k, r in rows.items():
        if (k.startswith("itrlaya_") or k.startswith("itrintern_")) and r.get("status") != "missing":
            L.append(f"| {k} (cross: non-Qwen agent; diff vs that agent's Full) | - | - | {','.join(r['seeds'])} | {100 * r['success_mean']:.1f} | "
                     f"{ci(r.get('succ_diff'))} | {ci(r.get('input_rel'), True)} |")
    L.append("")
    return L


def J_main():
    p = os.path.join(ITR, "results/extended", "main_results.json")
    return json.load(open(p)) if os.path.exists(p) else {}


def main():
    R = dict(generated=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), pairs={}, curves=[])
    L = [f"# extended ablations (generated {R['generated']})", "",
         "Test seed 0. Each variant is compared with ITR on the same episodes. Columns: success difference (variant - ITR, points; paired "
         "bootstrap 95% CI) and agent-input change (ratio of sums - 1, %). The 4B-agent sections compare ITR with Full, both with the "
         "Qwen3.5-4B agent (frozen 9B configurations, no retraining). Rows whose run is not complete are marked (partial) and are not final.", ""]
    for st, (base, var) in PAIRS.items():
        L += [f"## {st}", "", "| variant | run | n | variant succ | ITR succ | success diff [CI] | input vs ITR % [CI] | LLM calls vs ITR % | read rate (variant) | status |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for lab, run in var.items():
            c = compare(run, base)
            if not c.get("n"):
                continue
            R["pairs"].setdefault(st, {})[lab] = c
            rr = f"{100 * c['read_rate']:.0f}%" if c.get("read_rate") is not None else "-"
            L.append(f"| {lab} | {run} | {c['n']} | {c['succ_count_m']} | {c['succ_count_ref']} | {ci(c['succ_diff'])} | {ci(c['input_rel'], True)} | "
                     f"{ci(c['calls_rel'], True)} | {rr} | {c['status']}{'' if c['status'] == 'done' else ' (partial)'} |")
        L.append("")
    rows = []
    for st, runs in CURVES.items():
        for run in runs:
            c = compare(run, DEV_FULL[st])
            if not c.get("n"):
                continue
            rows.append(dict(setting=st, run=run, n=c["n"], success=100 * c["success_m"], full_success=100 * c["success_ref"], input=c["input_m"],
                             full_input=c["input_ref"], read_rate=c.get("read_rate"), status=c["status"]))
    R["curves"] = rows
    if rows:
        with open(os.path.join(ITR, "results/extended", "read_rate_curves.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        try:
            import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
            sts = sorted({r["setting"] for r in rows})
            fig, axs = plt.subplots(1, len(sts), figsize=(4.6 * len(sts), 3.8))
            for ax, st in zip(axs if len(sts) > 1 else [axs], sts):
                for fam, mk in (("itr4r", "o-"), ("itr3r", "o-"), ("thresh", "s--"), ("self", "^:"), ("dec4b", "v:"), ("laya", "d:")):
                    pts = sorted([(r["read_rate"] or 0, r["success"]) for r in rows if r["setting"] == st and fam in r["run"] and (fam != "itr4r" or "self" not in r["run"])])
                    if pts:
                        ax.plot([p[0] * 100 for p in pts], [p[1] for p in pts], mk, label=fam)
                full = next((r["full_success"] for r in rows if r["setting"] == st), None)
                if full is not None:
                    ax.axhline(full, color="grey", lw=1, label="Full (dev)")
                ax.set_title(st); ax.set_xlabel("realised read rate %"); ax.set_ylabel("dev success %"); ax.legend(fontsize=7)
            fig.tight_layout(); fig.savefig(os.path.join(ITR, "results/extended", "read_rate_curves.png"), dpi=150)
        except Exception as e:
            print("figure failed", e)
    L += models_section(R)
    L += ["## Read-rate curves (dev; closed loop)", "", "| setting | run | n | success % | Full success % | agent input | Full input | realised read rate |",
          "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        rr = f"{100 * r['read_rate']:.0f}%" if r["read_rate"] is not None else "-"
        L.append(f"| {r['setting']} | {r['run']} | {r['n']} | {r['success']:.1f} | {r['full_success']:.1f} | {r['input']:.0f} | {r['full_input']:.0f} | {rr} |")
    L += ["", "![read-rate curves](../results/extended/read_rate_curves.png)", "", "Data: results/extended/read_rate_curves.csv; all comparisons: results/extended/ablations.json.", ""]
    json.dump(R, open(os.path.join(ITR, "results/extended", "ablations.json"), "w"), indent=1, default=float)
    open(os.path.join(ITR, "reports/extended", "ablations.md"), "w").write("\n".join(L) + "\n")
    print("ablations written")


if __name__ == "__main__":
    main()
