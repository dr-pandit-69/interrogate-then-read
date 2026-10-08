import argparse, collections, json, os, time
import numpy as np
from itr.common import ITR
from itr.analysis.load_runs import load_run, by_episode, ratio_ci, mean_ci, is_error_obs, mentions, append_notes

BENCH = ["alfworld", "scienceworld", "webshop"]
GO_B = 0.50


def outcome_proxy(bench, s, prev, e, entities):
    cats = []
    if not e.get("planned_valid", True):
        cats.append("planned_invalid")
    prev_inv = bool(prev and (prev.get("env") or {}).get("invalid"))
    if is_error_obs(bench, s.get("obs_text"), prev_inv):
        cats.append("error_obs")
    pt = (prev or {}).get("obs_text") or ""
    if any(mentions(x, s.get("obs_text") or "") and not mentions(x, pt) for x in (entities or [])):
        cats.append("target_found")
    return cats or ["other"]


def analyse(bench, run):
    eps, st = load_run(run)
    if not eps:
        return None
    E = {e["episode_id"]: e for e in eps}
    S = by_episode(st)
    per_ep = []
    pos = collections.defaultdict(lambda: [0, 0])
    pos_valid = collections.defaultdict(lambda: [0, 0])
    typ = collections.defaultdict(lambda: [0, 0])
    styp = collections.defaultdict(lambda: [0, 0])
    reasons = collections.Counter()
    div_cat, div_first = collections.Counter(), collections.Counter()
    plan_len, n_exp, exp_idx_none = [], [], 0
    plan_tok = dict(prompt=[], cached=[], decode=[])
    step_tok = dict(prompt=[], cached=[], decode=[])
    fallback = parse_fail = trunc = drops = 0
    err_steps = 0
    for eid, e in E.items():
        steps = [s for s in S.get(eid, []) if "obs_id" in s]
        T = e["steps"]
        cont = [p for s in steps for p in s.get("probe", []) if p["kind"] == "cont"]
        plan = [p for s in steps for p in s.get("probe", []) if p["kind"] == "plan"]
        skip = sum(p["agree"] for p in cont)
        n_err, skip_err = 0, 0
        for i, s_ in enumerate(steps):
            pv = steps[i - 1] if i > 0 else None
            if pv is not None and is_error_obs(bench, s_.get("obs_text"), (pv.get("env") or {}).get("invalid")):
                n_err += 1
                skip_err += sum(p["agree"] for p in s_.get("probe", []) if p["kind"] == "cont")
        inv = sum(1 for s_ in steps if (s_.get("env") or {}).get("invalid"))
        ub = sum(max(len(p["actions"]) - 1, 0) for p in e.get("plans", []))
        per_ep.append(dict(T=T, skip=skip, n_cont=len(cont), cont_agree=skip, n_plan=len(plan), plan_agree=sum(p["agree"] for p in plan),
                           plan_calls=e.get("plan_calls", 0), success=float(e["success"]), score=e["score"], ub=ub,
                           n_err=n_err, skip_err=skip_err, stepwise_invalid=inv))
        for p in plan + cont:
            pos[p["pos"]][0] += p["agree"]; pos[p["pos"]][1] += 1
            if p.get("planned") is not None:
                pos_valid[p["pos"]][0] += int(p.get("planned_valid", False)); pos_valid[p["pos"]][1] += 1
        for p in cont:
            typ[p.get("planned_type", "?")][0] += p["agree"]; typ[p.get("planned_type", "?")][1] += 1
            styp[p.get("step_type", "?")][0] += p["agree"]; styp[p.get("step_type", "?")][1] += 1
        for p in e.get("plans", []):
            reasons[p["reason"]] += 1
            plan_len.append(len(p["actions"])); n_exp.append(len(p["expects"]))
            exp_idx_none += sum(1 for x in p["expects"] if x[0] is None)
            plan_tok["prompt"].append(p["prompt_tokens"]); plan_tok["cached"].append(p["cached_tokens"]); plan_tok["decode"].append(p["completion_tokens"])
            fallback += int(bool(p.get("fallback"))); parse_fail += int(not p.get("parse_ok", True))
            trunc += int(p.get("finish") == "length"); drops += int((p.get("dropped") or 0) > 0)
        for i, s in enumerate(steps):
            prev = steps[i - 1] if i > 0 else None
            if prev is not None and is_error_obs(bench, s.get("obs_text"), (prev.get("env") or {}).get("invalid")):
                err_steps += 1
            for c in s.get("agent_calls", []):
                if c.get("role") == "main":
                    step_tok["prompt"].append(c["prompt_tokens"]); step_tok["cached"].append(c["cached_tokens"]); step_tok["decode"].append(c["completion_tokens"])
            for p in s.get("probe", []):
                if p["kind"] == "cont" and not p["agree"]:
                    cats = outcome_proxy(bench, s, prev, p, e.get("entities"))
                    for c in cats:
                        div_cat[c] += 1
                    div_first[cats[0]] += 1
    T = np.array([r["T"] for r in per_ep]); K = np.array([r["skip"] for r in per_ep])
    share = ratio_ci(K, T)
    calls_full = T + 1
    calls_ideal = T - K + 1
    R = dict(run=run, n_episodes=len(per_ep), steps_total=int(T.sum()), steps_mean=float(T.mean()),
             success=mean_ci([r["success"] for r in per_ep]), score=mean_ci([r["score"] for r in per_ep]),
             skippable_share=share, skippable_share_episode_mean=float(np.mean(K / np.maximum(T, 1))),
             go_b=bool(share[0] >= GO_B),
             cont_agreement=ratio_ci([r["cont_agree"] for r in per_ep], [r["n_cont"] for r in per_ep]),
             p1_agreement=ratio_ci([r["plan_agree"] for r in per_ep], [r["n_plan"] for r in per_ep]),
             plan_calls_per_step=float(sum(r["plan_calls"] for r in per_ep) / max(T.sum(), 1)),
             upper_bound_share=float(sum(r["ub"] for r in per_ep) / max(T.sum(), 1)),
             ideal_call_reduction=ratio_ci(calls_full - calls_ideal, calls_full),
             share_steps_after_error=ratio_ci([r["n_err"] for r in per_ep], T),
             skippable_share_excl_error_steps=ratio_ci(K - np.array([r["skip_err"] for r in per_ep]), T - np.array([r["n_err"] for r in per_ep])),
             stepwise_invalid_rate=ratio_ci([r["stepwise_invalid"] for r in per_ep], T),
             by_position={int(k): dict(n=v[1], agree=v[0] / max(v[1], 1)) for k, v in sorted(pos.items())},
             validity_by_position={int(k): dict(n=v[1], valid=v[0] / max(v[1], 1)) for k, v in sorted(pos_valid.items())},
             by_planned_type={k: dict(n=v[1], agree=v[0] / max(v[1], 1)) for k, v in sorted(typ.items(), key=lambda x: -x[1][1])},
             by_step_type={k: dict(n=v[1], agree=v[0] / max(v[1], 1)) for k, v in sorted(styp.items(), key=lambda x: -x[1][1])},
             replan_reasons=dict(reasons), plan_len_mean=float(np.mean(plan_len)) if plan_len else None,
             plan_len_hist={int(k): int(v) for k, v in sorted(collections.Counter(plan_len).items())},
             expects_mean=float(np.mean(n_exp)) if n_exp else None, expects_without_index=exp_idx_none,
             n_plans=len(plan_len), plan_fallback_actionline=fallback, plan_parse_fail=parse_fail, plan_truncated=trunc, plan_ctx_drops=drops,
             plan_tokens={k: float(np.mean(v)) if v else None for k, v in plan_tok.items()},
             step_tokens={k: float(np.mean(v)) if v else None for k, v in step_tok.items()},
             divergence_outcome_multilabel=dict(div_cat), divergence_outcome_priority=dict(div_first),
             n_cont_divergences=int(sum(div_first.values())), error_obs_steps=err_steps)
    return R


def fmt_ci(t, pct=True):
    f = 100 if pct else 1
    return f"{f * t[0]:.1f} [{f * t[1]:.1f}, {f * t[2]:.1f}]"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--suffix", default="dev_planprobe_s0")
    ap.add_argument("--tag", default="", help="output name tag (fix-pilot), e.g. _FIX"); ap.add_argument("--title", default="Pilot B: plan predictability")
    a = ap.parse_args()
    R = dict(generated=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), go_threshold=GO_B, bench={})
    for b in BENCH:
        run = f"{b}_{a.suffix}"
        man_p = os.path.join(ITR, "runs/base", run, "manifest.json")
        r = analyse(b, run)
        if r:
            r["status"] = json.load(open(man_p)).get("status") if os.path.exists(man_p) else "?"
            R["bench"][b] = r
    R["go_b"] = all(R["bench"].get(b, {}).get("go_b", False) for b in ("alfworld", "scienceworld"))
    os.makedirs(os.path.join(ITR, "results/base"), exist_ok=True)
    json.dump(R, open(os.path.join(ITR, "results/base", f"pilot_b{a.tag}.json"), "w"), indent=1)
    L = [f"# {a.title} (generated {R['generated']})", "", f"Runs: `runs/base/<benchmark>_{a.suffix}`.", "",
         "Behaviour: the v1 step-wise Full agent (Qwen3.5-9B, thinking off) chooses and executes every action on 30 dev episodes per "
         "benchmark. A plan-mode probe (same system prompt, exemplars and history, plus the plan instruction in "
         "`configs/base/plan_prompt.json`; <= 256 new tokens; aux, never executed) proposes up to 5 actions and up to 3 step-indexed "
         "expectations at step 0, when its plan is exhausted, at the step where a planned continuation diverges from the step-wise "
         "action, and at the step after a plan whose first action diverged. Actions are compared after v1 canonicalisation.", "",
         "**Skippable share** = continuation steps (plan position >= 2) whose planned action equals the step-wise action / all steps. "
         "Those are the steps a closed loop could execute without an LLM call if it detected every divergence. 95% CIs: episode bootstrap.", "",
         "## Headline", "",
         "| benchmark | run status | episodes | steps | behaviour success % | **skippable share %** | Go B (>= 50%) | continuation agreement % | position-1 agreement % | plan calls / step | ideal LLM-call reduction % (perfect divergence detection) |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for b, r in R["bench"].items():
        L.append(f"| {b} | {r['status']} | {r['n_episodes']} | {r['steps_total']} | {fmt_ci(r['success'])} | **{fmt_ci(r['skippable_share'])}** | "
                 f"{'PASS' if r['go_b'] else ('FAIL' if b != 'webshop' else 'n/a (reported only): ' + ('pass' if r['go_b'] else 'fail'))} | "
                 f"{fmt_ci(r['cont_agreement'])} | {fmt_ci(r['p1_agreement'])} | {r['plan_calls_per_step']:.2f} | "
                 f"{fmt_ci(r['ideal_call_reduction'])} |")
    L += ["", f"**Go B (ALFWorld and ScienceWorld >= 50%): {'PASS' if R['go_b'] else 'FAIL'}**", "",
          "## Diagnostics (not part of the Go B metric)", "",
          "| benchmark | step-wise actions invalid % | steps that follow an error observation % | skippable share among steps that do not follow an error observation % |",
          "|---|---|---|---|"]
    for b, r in R["bench"].items():
        L.append(f"| {b} | {fmt_ci(r['stepwise_invalid_rate'])} | {fmt_ci(r['share_steps_after_error'])} | {fmt_ci(r['skippable_share_excl_error_steps'])} |")
    L += [""]
    L += ["## Agreement by plan position (position 1 = the new plan's first action vs the step-wise action at the plan step)", "",
          "| benchmark | " + " | ".join(f"pos {i}: agree % (n)" for i in range(1, 6)) + " |", "|---|" + "---|" * 5]
    for b, r in R["bench"].items():
        L.append(f"| {b} | " + " | ".join(f"{100 * r['by_position'][i]['agree']:.0f} ({r['by_position'][i]['n']})" if i in r["by_position"] else "-" for i in range(1, 6)) + " |")
    L += ["", "## Validity of planned actions (admissible at the step where they would be executed; v1 replay_validity.valid)", "",
          "| benchmark | " + " | ".join(f"pos {i}: valid % (n)" for i in range(1, 6)) + " |", "|---|" + "---|" * 5]
    for b, r in R["bench"].items():
        L.append(f"| {b} | " + " | ".join(f"{100 * r['validity_by_position'][i]['valid']:.0f} ({r['validity_by_position'][i]['n']})" if i in r["validity_by_position"] else "-" for i in range(1, 6)) + " |")
    L += ["", "## Continuation agreement by step type (v1 step typing)", ""]
    for b, r in R["bench"].items():
        L.append(f"- **{b}**, by planned-action type: " + "; ".join(f"{k} {100 * v['agree']:.0f}% (n={v['n']})" for k, v in r["by_planned_type"].items()))
        L.append(f"  - by step-wise action type: " + "; ".join(f"{k} {100 * v['agree']:.0f}% (n={v['n']})" for k, v in r["by_step_type"].items()))
    L += ["", "## Plans", "",
          "| benchmark | plans | mean length | length histogram | expectations / plan | expectations without index | 'Action:' fallback | unparsable | truncated at 256 | context drops | re-plan reasons |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for b, r in R["bench"].items():
        L.append(f"| {b} | {r['n_plans']} | {r['plan_len_mean']:.2f} | {r['plan_len_hist']} | {r['expects_mean']:.2f} | {r['expects_without_index']} | "
                 f"{r['plan_fallback_actionline']} | {r['plan_parse_fail']} | {r['plan_truncated']} | {r['plan_ctx_drops']} | {r['replan_reasons']} |")
    L += ["", "## Tokens per call: plan calls vs step-wise calls", "",
          "| benchmark | step call prompt | step call cached | step call decode | plan call prompt | plan call cached | plan call decode |", "|---|---|---|---|---|---|---|"]
    for b, r in R["bench"].items():
        s, p = r["step_tokens"], r["plan_tokens"]
        L.append(f"| {b} | {s['prompt']:.0f} | {s['cached']:.0f} | {s['decode']:.1f} | {p['prompt']:.0f} | {p['cached']:.0f} | {p['decode']:.1f} |")
    L += ["", "## Divergence outcome proxy (continuation divergences)", "",
          "Categories, in priority order: the planned action is invalid; the current observation reports an error or failure "
          "(the previous action was invalid, or an error regex matches); a goal entity newly appears in the current observation "
          "(target found); other (the agent simply chose differently).", "",
          "| benchmark | continuation divergences | planned invalid | error observation | target found | other | multi-label counts | steps after an error observation |",
          "|---|---|---|---|---|---|---|---|"]
    for b, r in R["bench"].items():
        d = r["divergence_outcome_priority"]; n = max(r["n_cont_divergences"], 1)
        L.append(f"| {b} | {r['n_cont_divergences']} | " + " | ".join(f"{d.get(k, 0)} ({100 * d.get(k, 0) / n:.0f}%)" for k in ("planned_invalid", "error_obs", "target_found", "other"))
                 + f" | {r['divergence_outcome_multilabel']} | {r['error_obs_steps']} |")
    rp = os.path.join(ITR, "reports/base", f"PILOT_B_PLANS{a.tag}.md")
    open(rp, "w").write("\n".join(L) + "\n")
    append_notes(rp)
    print("\n".join(L))


if __name__ == "__main__":
    main()
