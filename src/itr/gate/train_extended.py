import json, os, sys, time
import numpy as np
from sklearn.metrics import roc_auc_score
from itr.common import ITR
from itr.gate.model import Controller
from itr.analysis.compare import load_eps
from itr.gate.fitting import fit_cv_lr, oof_predict, auroc_ci
from itr.gate.train import op_point

SETTINGS = {"fever": ["fever_dev_paired_s0"], "toolqa": ["toolqa_dev_paired_s0"], "hotpotqa": ["hotpotqa_dev_paired_s0"],
            "medagent": ["medagent_dev_paired_s0"]}
CONF = ["S_lp_mean", "S_lp_min", "S_p_first", "S_conf_missing"]


def items_of(runs):
    E, S = {}, {}
    for run in runs:
        e_, s_ = load_eps(run, steps=True)
        for k in e_:
            if k not in E:
                E[k], S[k] = e_[k], s_[k]
    out = []
    for eid, steps in S.items():
        for s in steps:
            if "label" not in s or "features" not in s or "harmful" not in s:
                continue
            f = s["features"]
            forced = None
            if s.get("obs_id") == 0:
                forced = "first_obs"
            elif s.get("prev_invalid") and not s.get("repaired"):
                forced = "after_invalid"
            elif f.get("G2_has") and f.get("G2_p", 0) > 0.5:
                forced = "p_error"
            f = dict(f)
            f.update(S_lp_mean=s.get("S_lp_mean") if s.get("S_lp_mean") is not None else 0.0, S_lp_min=s.get("S_lp_min") if s.get("S_lp_min") is not None else 0.0,
                     S_p_first=s.get("S_p_first") if s.get("S_p_first") is not None else 0.0, S_conf_missing=float(s.get("S_lp_mean") is None))
            out.append(dict(episode_id=eid, obs_id=s["obs_id"], y=int(s["label"]), harm=int(s["harmful"]), f=f, forced=forced,
                            conf_min=f.get("conf_min", 1.0), L=s.get("L"), source=s.get("source_action"), a_R=s.get("a_R"), a_S=s.get("a_S")))
    return out, len(E)


def train(st, runs, tag=""):
    its, n_eps = items_of(runs)
    r = dict(runs=runs, episodes=n_eps, paired=len(its), forced=sum(1 for x in its if x["forced"]),
             forced_by={k: sum(1 for x in its if x["forced"] == k) for k in ("first_obs", "after_invalid", "p_error")})
    g = [x for x in its if not x["forced"]]
    r["gated"] = len(g)
    if not g:
        r["note"] = "no gated paired items"
        return r, None
    names_all = sorted(k for k in g[0]["f"] if isinstance(g[0]["f"][k], (int, float)))
    names_base = [n for n in names_all if n not in CONF]
    y = np.array([x["y"] for x in g], int); h = np.array([x["harm"] for x in g], int); grp = np.array([x["episode_id"] for x in g])
    r.update(div_gated=float(y.mean()), harm_gated=float(h.mean()), n_episodes_gated=int(len(set(grp))))
    out_ctrl = None
    for variant, names in (("with_confidence", names_all), ("base", names_base)):
        X = np.nan_to_num(np.array([[float(x["f"].get(n, 0.0) or 0.0) for n in names] for x in g]))
        v = dict(features=names)
        if len(g) >= 20 and len(set(y)) == 2 and len(set(grp)) >= 5:
            p = oof_predict(X, y, grp)
            v["auroc"] = float(roc_auc_score(y, p)); v["auroc_ci"] = auroc_ci(y, p, grp)
            v["auroc_harm"] = float(roc_auc_score(h, p)) if len(set(h)) == 2 else None
            v["a2_thetas"] = {"0": float("inf"), "30": float(np.quantile(p, 0.70)), "60": float(np.quantile(p, 0.40))}
            cands, chosen = op_point(p, y, h)
            v["offline_candidates"], v["offline_chosen"] = cands, chosen
            sc, m, C = fit_cv_lr(X, y, grp)
            v["C"] = C
            v["coef"] = dict(sorted(zip(names, [float(c) for c in m.coef_[0]]), key=lambda kv: -abs(kv[1]))[:14])
            ctrl = Controller(names, sc, m, meta=dict(C=C, setting=st, n=len(g), oof_auroc=v["auroc"], variant=variant, reader_tag=tag,
                                                      a2_thetas=v["a2_thetas"], trained=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())))
            path = os.path.join(ITR, "configs/extended", f"controller_{st}{('_' + tag) if tag else ''}{'' if variant == 'with_confidence' else '_base'}.pkl")
            ctrl.save(path)
            v["controller"] = os.path.relpath(path, ITR)
            if variant == "with_confidence":
                out_ctrl = v["controller"]
        else:
            v["note"] = "too few gated items, a single class, or fewer than 5 episodes"
        r[variant] = v
    cm = np.array([x["conf_min"] for x in g])
    r["thresh_taus"] = {"0": 0.0, "30": float(np.quantile(cm, 0.30)), "60": float(np.quantile(cm, 0.60))}
    r["auroc_thresh"] = float(roc_auc_score(y, -cm)) if len(set(y)) == 2 else None
    L = np.array([x["L"] or 0 for x in g], float)
    r["auroc_length"] = float(roc_auc_score(y, L)) if len(set(y)) == 2 else None
    r["length_quantiles"] = {q: float(np.quantile(L, q)) for q in (0.1, 0.25, 0.4, 0.5, 0.7, 0.9)}
    wc = r.get("with_confidence", {}); bs = r.get("base", {})
    r["confidence_gain"] = (wc.get("auroc") - bs.get("auroc")) if (wc.get("auroc") is not None and bs.get("auroc") is not None) else None
    return r, out_ctrl


def report(R):
    L = [f"# extended gate (generated {R['generated']})", "",
         "Gate pairs: dev paired decisions (card view vs full view at the same state; behaviour Full), 50 FEVER dev claims stratified by label and "
         "60 ToolQA dev questions stratified by level and domain (seed 2026). Procedure: main gate training (itr.gate.train) with the extended cards.", "",
         "## As frozen (clarification 10)", "",
         "- **Decide-then-verify: yes** (cfg `dtv: true`). The agent first acts from the card; the controller then decides with the reader features "
         "plus that action's confidence; on READ the agent decides again with the full observation and only that action runs. Both calls are counted.",
         "- **Forced reads** (not gated): the first observation; after an invalid command that was not repaired; p(error) > 0.5 "
         "(ToolQA's 'empty or error' answer; FEVER has no error question). A reader error also forces a read.",
         "- **Not gated:** observations shorter than 2x their card are shown in full  length rule; no reader call if shorter than 2x the handle).",
         "- **Stall hint:** not adopted ; not used in extended.", "",
         "## Results per setting", "",
         "| setting | episodes | paired | forced | gated | divergence | harmful | AUROC (with confidence) [95% CI] | AUROC base | conf. gain | AUROC Thresh (conf_min) | AUROC length |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for st, r in R["settings"].items():
        wc, bs = r.get("with_confidence", {}), r.get("base", {})
        f = lambda v: f"{v:.3f}" if isinstance(v, float) else "-"
        ci = wc.get("auroc_ci")
        L.append(f"| {st} | {r['episodes']} | {r['paired']} | {r['forced']} | {r['gated']} | {f(r.get('div_gated'))} | {f(r.get('harm_gated'))} | "
                 f"{f(wc.get('auroc'))} [{f(ci[0]) if ci else '-'}, {f(ci[1]) if ci else '-'}] | {f(bs.get('auroc'))} | {f(r.get('confidence_gain'))} | "
                 f"{f(r.get('auroc_thresh'))} | {f(r.get('auroc_length'))} |")
    L += ["", "## Candidate operating points (the read-rate rule; chosen closed-loop on dev in pilots.md)", ""]
    for st, r in R["settings"].items():
        wc = r.get("with_confidence", {})
        L.append(f"- **{st}**: ITR theta (read if p >= theta): {json.dumps({k: (round(v, 4) if v != float('inf') else 'inf') for k, v in (wc.get('a2_thetas') or {}).items()})}; "
                 f"Thresh tau (read if conf_min < tau): {json.dumps({k: round(v, 4) for k, v in (r.get('thresh_taus') or {}).items()})}; "
                 f"forced by rule: {r['forced_by']}; controller `{wc.get('controller')}` (C={wc.get('C')}).")
        if wc.get("features"):
            L.append(f"  - features ({len(wc['features'])}): {', '.join(wc['features'])}")
        if wc.get("coef"):
            L.append(f"  - largest standardized coefficients: {', '.join(f'{k} {v:+.2f}' for k, v in wc['coef'].items())}")
    return "\n".join(L) + "\n"


def main():
    tag = ""
    settings = dict(SETTINGS)
    a = sys.argv[1:]
    if "--reader-tag" in a:
        tag = a[a.index("--reader-tag") + 1]
    if "--runs" in a:
        settings = {}
        for spec in a[a.index("--runs") + 1:]:
            if spec.startswith("--"):
                break
            k, v = spec.split("=", 1); settings[k] = v.split(",")
    R = dict(generated=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), reader_tag=tag, settings={})
    for st, runs in settings.items():
        R["settings"][st], _ = train(st, runs, tag)
    os.makedirs(os.path.join(ITR, "results/extended"), exist_ok=True)
    json.dump(R, open(os.path.join(ITR, "results/extended", f"gate_extended{('_' + tag) if tag else ''}.json"), "w"), indent=1, default=str)
    if not tag:
        open(os.path.join(ITR, "reports/extended", "gate.md"), "w").write(report(R))
    print(json.dumps({st: {k: r.get(k) for k in ("paired", "gated", "div_gated", "confidence_gain")} | {"auroc": (r.get("with_confidence") or {}).get("auroc")}
                      for st, r in R["settings"].items()}, default=str))


if __name__ == "__main__":
    main()
