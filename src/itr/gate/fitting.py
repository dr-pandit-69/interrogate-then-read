import argparse, gzip, json, os, pickle, time
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, log_loss
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from itr.agent import ReaderClient
from itr.common import ITR
from itr.gate.model import Controller
from itr.gate.reader_checks import build_checks, reader_state, reader_payload, check_features, feature_names
from itr.analysis.load_runs import load_run, by_episode, is_error_obs, append_notes
from itr.analysis.plan_probe_report import outcome_proxy

BENCH = ["alfworld", "scienceworld", "webshop"]
BUDGET = 0.05
HARMFUL = ("planned_invalid", "error_obs", "target_found")
TAG = ""


def out_items():
    return os.path.join(ITR, "results/base", f"pilot_c{TAG}_items.jsonl.gz")


def collect(bench, run):
    eps, st = load_run(run)
    E = {e["episode_id"]: e for e in eps}
    S = by_episode(st)
    items = []
    for eid, e in E.items():
        steps = [s for s in S.get(eid, []) if "obs_id" in s]
        for i, s in enumerate(steps):
            prev = steps[i - 1] if i > 0 else None
            for p in s.get("probe", []):
                if p["kind"] != "cont":
                    continue
                items.append(dict(bench=bench, episode_id=eid, obs_id=s["obs_id"], t=s.get("t"), plan_id=p["plan_id"], pos=p["pos"],
                                  goal=e["goal"], prev_action=s.get("source_action"), obs=s.get("obs_text") or "",
                                  planned=p["planned"], alternatives=p.get("alternatives") or [], expects=p.get("expects") or [],
                                  planned_type=p.get("planned_type"), planned_lp=p.get("planned_lp"), planned_valid=p.get("planned_valid"),
                                  y=1 - p["agree"], stepwise=p["stepwise"],
                                  env_error=bool(is_error_obs(bench, s.get("obs_text"), (prev or {}).get("env", {}).get("invalid"))),
                                  outcome=(outcome_proxy(bench, s, prev, p, e.get("entities")) if not p["agree"] else []),
                                  history_obs=[x.get("obs_text") or "" for x in steps[:i]][-20:]))
    return items


def answer_all(items, urls, chunk=48):
    from concurrent.futures import ThreadPoolExecutor
    clients = [ReaderClient(u, "decider-2b") for u in urls]
    for it in items:
        it["qs"] = build_checks(it["goal"], it["prev_action"], it["planned"], it["alternatives"], it["expects"], it["pos"],
                                seed_parts=(it["bench"], it["episode_id"], it["obs_id"], it["plan_id"]))
    chunks = [items[i:i + chunk] for i in range(0, len(items), chunk)]

    def run(k):
        ch = chunks[k]
        res, _ = clients[k % len(clients)].answer_many([{"state": reader_state(x["goal"], x["prev_action"], x["obs"]),
                                                          "questions": reader_payload(x["qs"])} for x in ch])
        for x, r in zip(ch, res):
            x["probs"] = [a["probs"] for a in r["answers"]]
            x["reader_tokens"] = r.get("tokens", 0)
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=2 * len(clients)) as ex:
        list(ex.map(run, range(len(chunks))))
    return time.time() - t0


def fit_cv_lr(X, y, groups, Cs=(0.01, 0.1, 1.0, 10.0), seed=0):
    best = None
    n_g = len(set(groups))
    for C in Cs:
        if n_g >= 3 and len(set(y)) == 2:
            ll = []
            for tr, va in GroupKFold(n_splits=3).split(X, y, groups):
                if len(set(y[tr])) < 2:
                    continue
                sc = StandardScaler().fit(X[tr])
                m = LogisticRegression(C=C, max_iter=5000, random_state=seed).fit(sc.transform(X[tr]), y[tr])
                ll.append(log_loss(y[va], m.predict_proba(sc.transform(X[va]))[:, 1], labels=[0, 1]))
            score = float(np.mean(ll)) if ll else 1e9
        else:
            score = 0.0
        if best is None or score < best[0]:
            best = (score, C)
    sc = StandardScaler().fit(X)
    m = LogisticRegression(C=best[1], max_iter=5000, random_state=seed).fit(sc.transform(X), y) if len(set(y)) == 2 else None
    return sc, m, best[1]


def oof_predict(X, y, groups, n_splits=5, seed=0):
    p = np.full(len(y), np.nan)
    k = min(n_splits, len(set(groups)))
    for tr, te in GroupKFold(n_splits=k).split(X, y, groups):
        if len(set(y[tr])) < 2:
            p[te] = y[tr].mean() if len(tr) else 0.5
            continue
        sc, m, _ = fit_cv_lr(X[tr], y[tr], groups[tr], seed=seed)
        p[te] = m.predict_proba(sc.transform(X[te]))[:, 1]
    return p


def skip_curve(score, y, forced, budget=BUDGET):
    n = len(y)
    g = np.where(~forced)[0]
    if n == 0:
        return dict(skip_rate=float("nan"), div_skipped=float("nan"), theta=None, n_skipped=0)
    order = g[np.argsort(score[g], kind="stable")]
    best = dict(skip_rate=0.0, div_skipped=0.0, theta=float("-inf"), n_skipped=0)
    cum = 0
    for j, idx in enumerate(order):
        cum += y[idx]
        m = j + 1
        if j + 1 < len(order) and score[order[j + 1]] == score[idx]:
            continue
        if cum / m <= budget:
            best = dict(skip_rate=m / n, div_skipped=cum / m, theta=float(score[idx]), n_skipped=m)
    return best


def operating_point(skip_mask, y, outcome):
    k = int(skip_mask.sum())
    harm = sum(1 for i in np.where(skip_mask)[0] if y[i] and any(c in HARMFUL for c in outcome[i]))
    return dict(skip_rate=k / max(len(y), 1), n_skipped=k, div_skipped=float(y[skip_mask].mean()) if k else float("nan"),
                harmful_skipped=harm / max(k, 1) if k else float("nan"))


def auroc(y, s):
    try:
        return float(roc_auc_score(y, s))
    except ValueError:
        return float("nan")


def auroc_ci(y, s, groups, B=1000, seed=0):
    rng = np.random.default_rng(seed)
    ug = np.array(sorted(set(groups)))
    gi = {g: np.where(groups == g)[0] for g in ug}
    vals = []
    for _ in range(B):
        idx = np.concatenate([gi[g] for g in rng.choice(ug, len(ug))])
        if len(set(y[idx])) == 2:
            vals.append(roc_auc_score(y[idx], s[idx]))
    return (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))) if vals else (float("nan"), float("nan"))


RULESETS = {
    "goal": ("p_error", "expectation_violated", "planned_invalid"),
    "goal+env": ("p_error", "expectation_violated", "planned_invalid", "env_error"),
    "reader_only": ("p_error", "expectation_violated"),
}


def evaluate(bench, items, with_lp=False, save_ctrl=False, ruleset="goal+env"):
    names = feature_names(bench, with_lp)
    F, rules = [], []
    for it in items:
        f, r = check_features(bench, it["qs"], it["probs"], it["obs"], it["pos"], it["planned_type"], it["history_obs"], it["planned_lp"])
        if not it.get("planned_valid", True):
            r = r + ["planned_invalid"]
        if it.get("env_error"):
            r = r + ["env_error"]
        r = [x for x in r if x in RULESETS[ruleset]]
        F.append(f); rules.append(r)
        it["features"], it["rules"] = f, r
    y = np.array([it["y"] for it in items], int)
    groups = np.array([it["episode_id"] for it in items])
    forced = np.array([bool(r) for r in rules])
    outcome = [it["outcome"] for it in items]
    X = np.nan_to_num(np.array([[float(f.get(n, 0.0) or 0.0) for n in names] for f in F]))
    R = dict(n_cont=len(y), base_div=float(y.mean()) if len(y) else float("nan"), n_forced=int(forced.sum()),
             forced_div=float(y[forced].mean()) if forced.any() else float("nan"),
             gated_div=float(y[~forced].mean()) if (~forced).any() else float("nan"),
             forced_rules={k: int(sum(1 for r in rules if k in r)) for k in ("p_error", "expectation_violated", "planned_invalid", "env_error")},
             ruleset=ruleset,
             n_episodes=len(set(groups)), features=names)
    g = ~forced
    p = np.full(len(y), 1.0)
    if g.sum() >= 10 and len(set(y[g])) == 2:
        p[g] = oof_predict(X[g], y[g], groups[g])
    R["auroc_gated"] = auroc(y[g], p[g]) if g.any() else float("nan")
    R["auroc_gated_ci"] = auroc_ci(y[g], p[g], groups[g]) if g.any() else (float("nan"),) * 2
    R["auroc_all"] = auroc(y, p)
    R["auroc_all_ci"] = auroc_ci(y, p, groups)
    op = skip_curve(p, y, forced)
    R["achievable"] = op
    R["achievable"].update(operating_point((p <= op["theta"]) & g if op["theta"] not in (None, float("-inf")) else np.zeros(len(y), bool), y, outcome))
    R["achievable"]["skip_rate_op"] = op["skip_rate"]
    nested = np.zeros(len(y), bool)
    k = min(5, len(set(groups)))
    for tr, te in GroupKFold(n_splits=k).split(X, y, groups):
        o = skip_curve(p[tr], y[tr], forced[tr])
        if o["theta"] not in (None, float("-inf")):
            nested[te] = (p[te] <= o["theta"]) & ~forced[te]
    R["nested_threshold"] = operating_point(nested, y, outcome)
    env = np.array([it["env_error"] for it in items])
    R["baseline_env_rules"] = operating_point(~env, y, outcome)
    R["baseline_rules_only"] = operating_point(~forced, y, outcome)
    exm = np.array([f["exp_min"] for f in F])
    R["baseline_thresh_expmin"] = dict(auroc=auroc(y, 1 - exm), **skip_curve(1 - exm, y, np.zeros(len(y), bool)))
    chp = np.array([f["ch_p"] for f in F])
    R["baseline_choice_p"] = dict(auroc=auroc(y, 1 - chp), **skip_curve(1 - chp, y, np.zeros(len(y), bool)))
    lp = np.array([it["planned_lp"] if it["planned_lp"] is not None else 0.0 for it in items])
    R["baseline_plan_logprob"] = dict(auroc=auroc(y, -lp), **skip_curve(-lp, y, np.zeros(len(y), bool)))
    R["go_c"] = bool(R["achievable"]["skip_rate_op"] >= 0.5 and R["auroc_gated"] >= 0.75)
    if save_ctrl and g.sum() >= 10 and len(set(y[g])) == 2:
        sc, m, C = fit_cv_lr(X[g], y[g], groups[g])
        ctrl = Controller(names, sc, m, meta=dict(C=C, n=int(g.sum()), theta=op["theta"], budget=BUDGET, with_lp=with_lp,
                                                  trained_on="Pilot B continuation steps (dev), gated only",
                                                  oof_auroc=R["auroc_gated"], achievable_skip_rate=op["skip_rate"]))
        os.makedirs(os.path.join(ITR, "configs/base"), exist_ok=True)
        tag = f"{bench}_{ruleset.replace('+', '_')}{'_lp' if with_lp else ''}{TAG}"
        ctrl.meta["ruleset"] = ruleset
        ctrl.save(os.path.join(ITR, "configs/base", f"controller_{tag}.pkl"))
        R["controller_saved"] = f"configs/base/controller_{tag}.pkl"
        R["coef"] = dict(zip(names, [float(c) for c in m.coef_[0]]))
    return R


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--suffix", default="dev_planprobe_s0")
    ap.add_argument("--urls", default="http://localhost:28100,http://localhost:28101"); ap.add_argument("--reuse", action="store_true")
    ap.add_argument("--tag", default="", help="output name tag (fix-pilot), e.g. _FIX")
    a = ap.parse_args()
    global TAG
    TAG = a.tag
    out = dict(generated=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), budget=BUDGET, bench={})
    all_items = []
    out["runs"] = f"runs/base/<benchmark>_{a.suffix}"
    if a.reuse and os.path.exists(out_items()):
        for ln in gzip.open(out_items(), "rt"):
            all_items.append(json.loads(ln))
    else:
        for b in BENCH:
            all_items += collect(b, f"{b}_{a.suffix}")
        dt = answer_all(all_items, a.urls.split(","))
        out["reader_seconds"] = dt
        with gzip.open(out_items(), "wt") as f:
            for it in all_items:
                f.write(json.dumps({k: v for k, v in it.items() if k != "history_obs"} | {"history_obs": it["history_obs"]}) + "\n")
    out["reader_tokens"] = int(sum(it.get("reader_tokens", 0) for it in all_items))
    out["n_items"] = len(all_items)
    for b in BENCH:
        its = [x for x in all_items if x["bench"] == b]
        if not its:
            continue
        out["bench"][b] = dict(main=evaluate(b, its, with_lp=False, save_ctrl=True, ruleset="goal+env"),
                               with_plan_lp=evaluate(b, its, with_lp=True, save_ctrl=True, ruleset="goal+env"),
                               goal_rules=evaluate(b, its, with_lp=False, save_ctrl=True, ruleset="goal"),
                               reader_only=evaluate(b, its, with_lp=False, save_ctrl=False, ruleset="reader_only"))
    out["go_c"] = all(out["bench"].get(b, {}).get("main", {}).get("go_c", False) for b in ("alfworld", "scienceworld"))
    json.dump(out, open(os.path.join(ITR, "results/base", f"pilot_c{TAG}.json"), "w"), indent=1, default=float)
    report(out)


def pct(x):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{100 * x:.1f}"


def report(out):
    L = [f"# Pilot C{TAG.replace('_', ' ')}: surprise detection (generated {out['generated']})", "", f"Runs: `{out.get('runs')}`.", "",
         "Offline on the Pilot B logs (dev). Items: every continuation step (plan position >= 2) of Pilot B. Label = 1[planned next "
         "action != step-wise action] (v1 canonicalisation). Decider-2B answers the closed-loop checks on the observation: the plan's "
         "expectations about this observation, G1, G2, G5, and a choice between the planned action and <= 3 admissible "
         "alternatives (`src/itr/gate/reader_checks.py`). Forced READ: p(error) > 0.5 or an expectation violated (p(expected) < 0.5). "
         "Forced READ (main rule set `goal+env`): reader p(error) > 0.5, an expectation violated (p(expected) < 0.5), an invalid "
         "planned action (admissibility check, closed-loop §5), or an environment error message in the observation (regex). "
         "Controller: L2 logistic regression on the gated (non-forced) steps; episode-grouped 5-fold CV, C by inner grouped 3-fold "
         "log-loss. **Achievable skip rate** = share of continuation steps skipped at the best threshold on the out-of-fold "
         f"scores with divergence among skipped <= {int(100 * out['budget'])}%; forced steps are never skipped. "
         "*Nested* = the threshold is chosen on the other folds and applied to the held-out fold (no selection on the evaluated fold).", "",
         f"Reader: {out['n_items']} items, {out['reader_tokens']} reader tokens" + (f", {out.get('reader_seconds', 0):.0f} s wall." if out.get("reader_seconds") else "."), "",
         "## Headline", "",
         "| benchmark | continuation steps (episodes) | divergence rate | forced READ (p_error / expect. violated / planned invalid / env error; overlapping) | divergence among forced | divergence among gated | **AUROC (gated, OOF) [95% CI]** | **achievable skip rate %** | divergence among skipped % | harmful among skipped % | nested-threshold skip % / div % | Go C |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for b, r in out["bench"].items():
        m = r["main"]; ac = m["achievable"]; ns = m["nested_threshold"]
        L.append(f"| {b} | {m['n_cont']} ({m['n_episodes']}) | {pct(m['base_div'])} | {m['n_forced']} ({m['forced_rules']['p_error']} / {m['forced_rules']['expectation_violated']} / {m['forced_rules']['planned_invalid']} / {m['forced_rules']['env_error']}) | "
                 f"{pct(m['forced_div'])} | {pct(m['gated_div'])} | **{m['auroc_gated']:.3f} [{m['auroc_gated_ci'][0]:.3f}, {m['auroc_gated_ci'][1]:.3f}]** | "
                 f"**{pct(ac['skip_rate_op'])}** | {pct(ac['div_skipped'])} | {pct(ac.get('harmful_skipped'))} | {pct(ns['skip_rate'])} / {pct(ns['div_skipped'])} | "
                 f"{'PASS' if m['go_c'] else 'FAIL'}{' (reported only)' if b == 'webshop' else ''} |")
    L += ["", f"**Go C (ALFWorld and ScienceWorld: achievable skip rate >= 50% and AUROC >= 0.75): {'PASS' if out['go_c'] else 'FAIL'}**", "",
          "## Baselines (skip rate % / divergence among skipped % / harmful among skipped %, or AUROC + achievable skip rate at the 5% budget)", "",
          "| benchmark | env-feedback rules (skip unless error) | reader rules only (skip all gated) | Thresh: min expectation confidence | choice p(planned) | plan-time log-prob of the planned action | LR + plan log-prob feature |",
          "|---|---|---|---|---|---|---|"]
    for b, r in out["bench"].items():
        m = r["main"]; e, ro, th, cp, lp = m["baseline_env_rules"], m["baseline_rules_only"], m["baseline_thresh_expmin"], m["baseline_choice_p"], m["baseline_plan_logprob"]
        w = r["with_plan_lp"]
        L.append(f"| {b} | {pct(e['skip_rate'])} / {pct(e['div_skipped'])} / {pct(e['harmful_skipped'])} | {pct(ro['skip_rate'])} / {pct(ro['div_skipped'])} / {pct(ro['harmful_skipped'])} | "
                 f"AUROC {th['auroc']:.3f}; skip {pct(th['skip_rate'])} | AUROC {cp['auroc']:.3f}; skip {pct(cp['skip_rate'])} | AUROC {lp['auroc']:.3f}; skip {pct(lp['skip_rate'])} | "
                 f"AUROC {w['auroc_gated']:.3f}; skip {pct(w['achievable']['skip_rate_op'])} |")
    L += ["", "## Forced-rule variants (same controller recipe)", "",
          "| benchmark | rule set | forced | divergence among gated % | AUROC gated | achievable skip % | div. among skipped % | harmful among skipped % | nested skip % / div % |",
          "|---|---|---|---|---|---|---|---|---|"]
    for b, r in out["bench"].items():
        for key, lab in (("reader_only", "reader rules only (first run)"), ("goal_rules", "goal: reader rules + invalid planned action"),
                         ("main", "goal+env (main)"), ("with_plan_lp", "goal+env, + plan log-prob feature")):
            m = r.get(key)
            if not m:
                continue
            ac, ns = m["achievable"], m["nested_threshold"]
            L.append(f"| {b} | {lab} | {m['n_forced']}/{m['n_cont']} | {pct(m['gated_div'])} | {m['auroc_gated']:.3f} | {pct(ac['skip_rate_op'])} | "
                     f"{pct(ac['div_skipped'])} | {pct(ac.get('harmful_skipped'))} | {pct(ns['skip_rate'])} / {pct(ns['div_skipped'])} |")
    L += ["", "## Controller coefficients (standardised features; positive = more likely to diverge)", ""]
    for b, r in out["bench"].items():
        c = r["main"].get("coef")
        if c:
            top = sorted(c.items(), key=lambda kv: -abs(kv[1]))[:10]
            L.append(f"- **{b}**: " + ", ".join(f"{k} {v:+.2f}" for k, v in top))
    rp = os.path.join(ITR, "reports/base", f"PILOT_C_SURPRISE{TAG}.md")
    open(rp, "w").write("\n".join(L) + "\n")
    append_notes(rp)
    print("\n".join(L))


if __name__ == "__main__":
    main()
