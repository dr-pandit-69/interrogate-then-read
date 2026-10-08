import json, os, time
import numpy as np
from sklearn.metrics import roc_auc_score
from itr.common import ITR
from itr.gate.model import Controller
from itr.analysis.compare import load_eps
from itr.gate.fitting import fit_cv_lr, oof_predict, auroc_ci

SETTINGS = {"web": ["web_train_paired_a4_s0", "web_train_paired_a4_b_s0"], "webhtml": ["webhtml_train_paired_a4_s0", "webhtml_train_paired_a4_b_s0"],
            "sciw": ["sciw_train_paired_c_s0"]}
CONF = ["S_lp_mean", "S_lp_min", "S_p_first", "S_conf_missing"]
READ_CANDIDATES = [0.15, 0.30, 0.50, 0.70, 0.85, 1.0]
DIV_MAX, HARM_MAX = 0.20, 0.03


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
                            conf_min=f.get("conf_min", 1.0), L=s.get("L"), page=s.get("page_type")))
    return out, len(E)


def op_point(score, y, h, rate_grid=READ_CANDIDATES):
    n = len(y)
    order = np.argsort(-score, kind="stable")
    cands = []
    for r in rate_grid:
        k = int(round(r * n))
        read = np.zeros(n, bool); read[order[:k]] = True
        skip = ~read
        thr = float(score[order[k - 1]]) if k > 0 else float("inf")
        ns = int(skip.sum())
        cands.append(dict(read_rate=r, theta=thr, n_skip=ns, div_skipped=float(y[skip].mean()) if ns else 0.0,
                          harm_skipped=float(h[skip].mean()) if ns else 0.0))
    ok = [c for c in cands if c["div_skipped"] <= DIV_MAX and c["harm_skipped"] <= HARM_MAX]
    chosen = max(ok, key=lambda c: c["n_skip"]) if ok else cands[-1]
    return cands, chosen


def main():
    R = dict(generated=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), settings={})
    gates = {}
    for st, run in SETTINGS.items():
        its, n_eps = items_of(run)
        if not its:
            continue
        g = [x for x in its if not x["forced"]]
        all_names = sorted(k for k in g[0]["f"] if isinstance(g[0]["f"][k], (int, float))) if g else []
        names_base = [n for n in all_names if n not in CONF]
        conf_auc = None
        if len(g) >= 20:
            Xc = np.nan_to_num(np.array([[float(x["f"].get(n, 0.0) or 0.0) for n in all_names] for x in g]))
            yc = np.array([x["y"] for x in g], int); gc = np.array([x["episode_id"] for x in g])
            if len(set(yc)) == 2:
                pc = oof_predict(Xc, yc, gc)
                conf_auc = float(roc_auc_score(yc, pc))
                sc_c, m_c, C_c = fit_cv_lr(Xc, yc, gc)
                Controller(all_names, sc_c, m_c, meta=dict(C=C_c, setting=st, n=len(g), oof_auroc=conf_auc, with_confidence=True,
                                                           a2_thetas={"30": float(np.quantile(pc, 0.70)), "60": float(np.quantile(pc, 0.40))})).save(
                    os.path.join(ITR, "configs/main", f"controller_{st}_conf.pkl"))
                conf_thetas = {"0": float("inf"), "30": float(np.quantile(pc, 0.70)), "60": float(np.quantile(pc, 0.40))}
        names = names_base
        X = np.nan_to_num(np.array([[float(x["f"].get(n, 0.0) or 0.0) for n in names] for x in g])) if g else np.zeros((0, 0))
        y = np.array([x["y"] for x in g], int); h = np.array([x["harm"] for x in g], int)
        grp = np.array([x["episode_id"] for x in g])
        r = dict(run="+".join(run), episodes=n_eps, paired=len(its), forced=sum(1 for x in its if x["forced"]),
                 forced_by={k: sum(1 for x in its if x["forced"] == k) for k in ("first_obs", "after_invalid", "p_error")},
                 gated=len(g), div_gated=float(y.mean()) if len(y) else None, harm_gated=float(h.mean()) if len(h) else None,
                 div_all=float(np.mean([x["y"] for x in its])), harm_all=float(np.mean([x["harm"] for x in its])))
        if len(g) >= 20 and len(set(y)) == 2:
            p = oof_predict(X, y, grp)
            r["auroc"] = float(roc_auc_score(y, p)); r["auroc_ci"] = auroc_ci(y, p, grp)
            try:
                r["auroc_harm"] = float(roc_auc_score(h, p)) if len(set(h)) == 2 else None
            except ValueError:
                r["auroc_harm"] = None
            cands, chosen = op_point(p, y, h)
            r["itr_candidates"], r["itr_chosen"] = cands, chosen
            r["a2_itr_thetas"] = {"0": float("inf"), "30": float(np.quantile(p, 0.70)), "60": float(np.quantile(p, 0.40))}
            sc, m, C = fit_cv_lr(X, y, grp)
            ctrl = Controller(names, sc, m, meta=dict(C=C, theta=chosen["theta"], read_rate=chosen["read_rate"], setting=st, n=len(g),
                                                       oof_auroc=r["auroc"], rule="div<=0.20 & harm<=0.03 among skipped"))
            path = os.path.join(ITR, "configs/main", f"controller_{st}.pkl")
            ctrl.save(path)
            r["controller"] = os.path.relpath(path, ITR)
            r["coef"] = dict(sorted(zip(names, [float(c) for c in m.coef_[0]]), key=lambda kv: -abs(kv[1]))[:12])
        else:
            r["note"] = "too few gated paired items or a single class"
        if len(g):
            cm = np.array([x["conf_min"] for x in g])
            r["a2_thresh_taus"] = {"0": 0.0, "30": float(np.quantile(cm, 0.30)), "60": float(np.quantile(cm, 0.60))}
            tcands, tch = op_point(-cm, y, h)
            r["thresh_candidates"], r["thresh_chosen"] = tcands, tch
            r["thresh_tau"] = -tch["theta"] if np.isfinite(tch["theta"]) else 0.0
            r["auroc_thresh"] = float(roc_auc_score(y, -np.array([x["conf_min"] for x in g]))) if len(set(y)) == 2 else None
        r["auroc_with_confidence"] = conf_auc
        r["confidence_gain"] = (conf_auc - r["auroc"]) if (conf_auc is not None and r.get("auroc") is not None) else None
        if conf_auc is not None:
            r["a2_itr_thetas_conf"] = conf_thetas
            r["controller_conf"] = f"configs/main/controller_{st}_conf.pkl"
        R["settings"][st] = r
        gates[st] = dict(controller=r.get("controller"), auroc=r.get("auroc"), a2_itr_thetas=r.get("a2_itr_thetas"),
                         controller_conf=r.get("controller_conf"), auroc_conf=r.get("auroc_with_confidence"), a2_itr_thetas_conf=r.get("a2_itr_thetas_conf"),
                         a2_thresh_taus=r.get("a2_thresh_taus"), offline_rule_theta=(r.get("itr_chosen") or {}).get("theta"),
                         offline_rule_read_rate=(r.get("itr_chosen") or {}).get("read_rate"), offline_rule_thresh_tau=r.get("thresh_tau"))
    gains = [st for st, r in R["settings"].items() if (r.get("confidence_gain") or 0) >= 0.05]
    R["dtv"] = len(gains) >= 2
    R["dtv_gain_settings"] = gains
    json.dump(dict(dtv=R["dtv"], dtv_gain_settings=gains, generated=R["generated"]), open(os.path.join(ITR, "configs/main", "gate_mode.json"), "w"), indent=1)
    json.dump(R, open(os.path.join(ITR, "results/main", "p4.json"), "w"), indent=1, default=float)
    json.dump(gates, open(os.path.join(ITR, "configs/main", "gates.json"), "w"), indent=1, default=float)
    L = [f"# gate training (generated {R['generated']})", "", "## Bottom line", "",
         f": OOF AUROC without / with the card-view action confidence: " + "; ".join(
             f"{st} {r.get('auroc', float('nan')):.3f} / {r.get('auroc_with_confidence') if r.get('auroc_with_confidence') is None else round(r['auroc_with_confidence'], 3)}"
             for st, r in R["settings"].items()) + f" -> decide-then-verify gate: **{'yes' if R['dtv'] else 'no'}** (gain >= 0.05 on {', '.join(gains) or 'no setting'}).", "",
         ": the operating point is chosen in closed loop (read-rate selection) among read rates 0% / ~30% / ~60%; the candidate thresholds below "
         "are quantiles of the out-of-fold scores. The offline divergence/harm rule is reported as a diagnostic only.", ""]
    for st, r in R["settings"].items():
        ch = r.get("itr_chosen") or {}
        a2 = r.get("a2_itr_thetas") or {}
        L.append(f"- **{st}** the read-rate rule candidates: ITR theta30 {a2.get('30', float('nan')):.4f}, theta60 {a2.get('60', float('nan')):.4f}; "
                 f"Thresh tau30 {(r.get('a2_thresh_taus') or {}).get('30', float('nan')):.3f}, tau60 {(r.get('a2_thresh_taus') or {}).get('60', float('nan')):.3f}"
                 f"{'; controller AUROC below 0.55: no better than chance' if (r.get('auroc') or 0) < 0.55 else ''}.")
        L.append(f"- **{st}** (diagnostic): {r['gated']} gated paired observations ({r['episodes']} train episodes); divergence {100 * (r['div_gated'] or 0):.0f}%, "
                 f"harmful {100 * (r['harm_gated'] or 0):.1f}%; controller AUROC {r.get('auroc', float('nan')):.3f}; operating point read rate "
                 f"{100 * ch.get('read_rate', float('nan')):.0f}% (skipped: divergence {100 * ch.get('div_skipped', 0):.0f}%, harmful {100 * ch.get('harm_skipped', 0):.1f}%).")
    L += ["", "Paired decisions: at every observation longer than L0 = 58 tokens the executed (behaviour = Full) call sees the full observation and an "
          "auxiliary call (never executed) sees its diet card; label = the canonical commands differ. Harmful = the card-view command is not admissible, "
          "or terminal/irreversible, or (WebShop) chooses a different product or option value. Forced observations are excluded from the gate.", "",
          "| setting | episodes | paired obs | forced (first / after invalid / p_error) | gated | divergence % (gated) | harmful % (gated) | controller AUROC [95% CI] | AUROC vs harm | Thresh AUROC |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for st, r in R["settings"].items():
        fb = r["forced_by"]; ci = r.get("auroc_ci", (float("nan"), float("nan")))
        L.append(f"| {st} | {r['episodes']} | {r['paired']} | {r['forced']} ({fb['first_obs']} / {fb['after_invalid']} / {fb['p_error']}) | {r['gated']} | "
                 f"{100 * (r['div_gated'] or 0):.1f} | {100 * (r['harm_gated'] or 0):.1f} | {r.get('auroc', float('nan')):.3f} [{ci[0]:.3f}, {ci[1]:.3f}] | "
                 f"{r.get('auroc_harm') if r.get('auroc_harm') is None else round(r['auroc_harm'], 3)} | {r.get('auroc_thresh') if r.get('auroc_thresh') is None else round(r['auroc_thresh'], 3)} |")
    for st, r in R["settings"].items():
        L += ["", f"### {st}: candidate operating points (out-of-fold scores; skipped = not read)", "",
              "| gate | read rate | threshold | skipped | divergence among skipped % | harmful among skipped % | chosen |", "|---|---|---|---|---|---|---|"]
        for gname, ck, chk in (("ITR (LR)", "itr_candidates", "itr_chosen"), ("Thresh (min confidence)", "thresh_candidates", "thresh_chosen")):
            for c in r.get(ck, []):
                L.append(f"| {gname} | {100 * c['read_rate']:.0f}% | {c['theta']:.4f} | {c['n_skip']} | {100 * c['div_skipped']:.1f} | {100 * c['harm_skipped']:.1f} | "
                         f"{'**yes**' if c == r.get(chk) else ''} |")
        if r.get("coef"):
            L.append("\nTop controller coefficients (standardised): " + ", ".join(f"{k} {v:+.2f}" for k, v in r["coef"].items()))
    open(os.path.join(ITR, "reports/main", "p4_gate.md"), "w").write("\n".join(L) + "\n")
    from itr.analysis.compare import append_notes as _an
    _an(os.path.join(ITR, "reports/main", "p4_gate.md"))
    print("\n".join(L[:8]))


if __name__ == "__main__":
    main()
