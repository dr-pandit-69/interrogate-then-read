import glob, gzip, json, os
import numpy as np
from itr.common import ITR

PARAMS = json.load(open(os.path.join(ITR, "configs/model_params.json")))
P_AGENT = {"9b": PARAMS["Qwen/Qwen3.5-9B"]["served_params"], "4b": PARAMS["Qwen/Qwen3.5-4B"]["served_params"]}


def _hub_params(repo):
    d = os.path.join(ITR, "hf_cache", "hub", "models--" + repo.replace("/", "--"), "snapshots")
    for snap in sorted(glob.glob(os.path.join(d, "*"))):
        ix = os.path.join(snap, "model.safetensors.index.json")
        if os.path.exists(ix):
            return json.load(open(ix)).get("metadata", {}).get("total_size", 0) / 2
    return None


for _tag, _repo in (("llama31", "meta-llama/Llama-3.1-8B-Instruct"), ("gemma3", "google/gemma-3-12b-it"), ("gemma3_4b", "google/gemma-3-4b-it"),
                    ("phi4mini", "microsoft/Phi-4-mini-instruct"), ("granite", "ibm-granite/granite-3.3-8b-instruct"),
                    ("mistral", "mistralai/Mistral-7B-Instruct-v0.3")):
    _p = PARAMS.get(_repo, {}).get("served_params") or _hub_params(_repo)
    if _p:
        P_AGENT[_tag] = _p
P_READER = PARAMS["Mapika/decider-2b"]["served_params"]
P_SUMM = PARAMS["Qwen/Qwen3.5-2B"]["served_params"]
ROOTS = ("runs/main", "runs/base", "runs", "runs/main/_superseded", "runs/extended")


def run_dir(run):
    for r in ROOTS:
        p = os.path.join(ITR, r, run)
        if os.path.isdir(p):
            return p
    return None


def load_eps(run, steps=False):
    rd = run_dir(run)
    if rd is None:
        return {}, {}
    E, S = {}, {}
    for p in sorted(glob.glob(os.path.join(rd, "eps", "*.json.gz"))):
        d = json.load(gzip.open(p))
        E[d["episode"]["episode_id"]] = d["episode"]
        if steps:
            S[d["episode"]["episode_id"]] = d["steps"]
    return E, S


def failed_eps(run):
    rd = run_dir(run)
    out = {}
    if rd is None:
        return out
    for p in sorted(glob.glob(os.path.join(rd, "failed", "*.json"))):
        try:
            d = json.load(open(p))
        except Exception:
            continue
        eid = d.get("episode_id")
        if eid and not os.path.exists(os.path.join(rd, "eps", os.path.basename(p)[:-5] + ".json.gz")):
            out[eid] = (d.get("error") or "")[-300:]
    return out


def manifest(run):
    rd = run_dir(run)
    try:
        return json.load(open(os.path.join(rd, "manifest.json")))
    except Exception:
        return {}


def metrics(e, agent="9b"):
    r = P_READER / P_AGENT[agent]
    s = P_SUMM / P_AGENT[agent]
    summ = e.get("summarizer_prompt_tokens", 0) + e.get("summarizer_decode_tokens", 0)
    m = dict(success=float(e["success"]), score=float(e["score"]), steps=e["steps"], calls=e["agent_calls"],
             input=e["prompt_tokens"], cached=e["cached_tokens"], uncached=e["prompt_tokens"] - e["cached_tokens"], decode=e["decode_tokens"],
             reader_calls=e.get("reader_calls", 0), reader_tokens=e.get("reader_tokens", 0), summ_tokens=summ,
             invalid=e.get("invalid_actions", 0), timeout=float(e.get("termination") == "step_limit"), drops=e.get("truncations", 0),
             parse_fail=e.get("parse_failures", 0), reads_N=e.get("reads", 0),
             rep_R1=e.get("itr_rep_R1", 0), rep_fuzzy=e.get("itr_rep_fuzzy", 0), rep_R2=e.get("itr_rep_R2", 0), rep_R3=e.get("itr_rep_R3", 0),
             rep_R4=e.get("itr_rep_R4", 0), inv_proposed=e.get("itr_invalid_proposed", 0), gated=e.get("itr_gated_obs", 0),
             cards=e.get("itr_card_obs", 0), read_obs=e.get("itr_read_obs", 0), reader_errors=e.get("itr_reader_errors", 0) + e.get("itr_repair_reader_errors", 0),
             menus=e.get("itr_menu_events", 0) or e.get("ambiguity", 0), wall=e.get("wall_time", 0.0))
    m["weighted"] = m["input"] + m["decode"] + m["reader_tokens"] * r + summ * s
    return m


def boot_mean_diff(a, b, B=10000, seed=0):
    d = np.asarray(a, float) - np.asarray(b, float)
    if len(d) == 0:
        return (float("nan"),) * 3
    rng = np.random.default_rng(seed)
    bs = d[rng.integers(0, len(d), size=(B, len(d)))].mean(1)
    return float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def boot_rel(a, b, B=10000, seed=0):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) == 0 or b.sum() == 0:
        return (float("nan"),) * 3
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(B, len(a)))
    bs = a[idx].sum(1) / np.maximum(b[idx].sum(1), 1e-9) - 1
    return float(a.sum() / b.sum() - 1), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def compare(run_m, run_ref, agent="9b"):
    M, _ = load_eps(run_m)
    F, _ = load_eps(run_ref)
    common = sorted(set(M) & set(F))
    mm = {k: metrics(M[k], agent) for k in common}
    ff = {k: metrics(F[k], agent) for k in common}
    out = dict(run=run_m, ref=run_ref, n=len(common), n_run=len(M), n_ref=len(F), status=manifest(run_m).get("status"))
    if not common:
        return out
    for key in ("success", "score", "steps", "calls", "input", "uncached", "decode", "reader_tokens", "weighted", "invalid", "timeout"):
        out[f"{key}_m"] = float(np.mean([mm[k][key] for k in common]))
        out[f"{key}_ref"] = float(np.mean([ff[k][key] for k in common]))
    out["succ_count_m"] = int(sum(mm[k]["success"] for k in common))
    out["succ_count_ref"] = int(sum(ff[k]["success"] for k in common))
    out["succ_diff"] = boot_mean_diff([mm[k]["success"] * 100 for k in common], [ff[k]["success"] * 100 for k in common])
    out["score_diff"] = boot_mean_diff([mm[k]["score"] for k in common], [ff[k]["score"] for k in common])
    for key in ("calls", "input", "uncached", "decode", "weighted", "steps", "invalid"):
        out[f"{key}_rel"] = boot_rel([mm[k][key] for k in common], [ff[k][key] for k in common])
    for key in ("rep_R1", "rep_fuzzy", "rep_R2", "rep_R3", "rep_R4", "inv_proposed", "gated", "cards", "read_obs", "reader_calls", "drops",
                "reader_errors", "menus", "parse_fail", "reads_N", "summ_tokens"):
        out[f"{key}_sum"] = int(sum(mm[k][key] for k in common))
    out["read_rate"] = (out["read_obs_sum"] / out["gated_sum"]) if out["gated_sum"] else None
    out["timeouts_m"] = int(sum(mm[k]["timeout"] for k in common)); out["timeouts_ref"] = int(sum(ff[k]["timeout"] for k in common))
    return out


def within_tol(c):
    allowed = max(1, int(round(c["n"] / 30.0)))
    return (c["succ_count_ref"] - c["succ_count_m"]) <= allowed and (c["score_m"] - c["score_ref"]) >= -3.0


def near_threshold(c):
    allowed = max(1, int(round(c["n"] / 30.0)))
    d = c["succ_count_ref"] - c["succ_count_m"]
    return abs(d - allowed) <= 1


def p2_pass(c):
    tol = within_tol(c)
    a = (c["calls_rel"][0] <= -0.08 or c["input_rel"][0] <= -0.08) and tol
    more = c["succ_count_m"] - c["succ_count_ref"] >= max(1, int(round(c["n"] / 30.0)))
    b = more and c["input_rel"][0] <= 0.05
    return bool(a or b), dict(rule_a=bool(a), rule_b=bool(b), within_tol=bool(tol))


def fmt_ci(t, pct=False, sign=True):
    if t is None or (isinstance(t, float) and np.isnan(t)):
        return "n/a"
    f = 100 if pct else 1
    sg = "+" if sign else ""
    return f"{f * t[0]:{sg}.1f} [{f * t[1]:{sg}.1f}, {f * t[2]:{sg}.1f}]"


def row(label, c):
    if not c.get("n"):
        return f"| {label} | {c.get('status')} | 0 | | | | | | | | | | |"
    rr = f"{c['rep_R1_sum']}/{c['rep_fuzzy_sum']}/{c['rep_R2_sum']}/{c['rep_R3_sum']}/{c['rep_R4_sum']}"
    return (f"| {label} | {c['status']} | {c['n']} | {100 * c['success_m']:.1f} ({c['succ_count_m']}) | {c['score_m']:.1f} | {fmt_ci(c['succ_diff'])} | "
            f"{fmt_ci(c['calls_rel'], True)} | {fmt_ci(c['input_rel'], True)} | {fmt_ci(c['uncached_rel'], True)} | {fmt_ci(c['decode_rel'], True)} | "
            f"{c['invalid_m']:.1f} vs {c['invalid_ref']:.1f} | {c['timeouts_m']} vs {c['timeouts_ref']} | {rr} | {c['reader_calls_sum']} / {c['reader_tokens_m'] if 'reader_tokens_m' in c else 0:.0f} |")


HEADER = ("| method | status | n | success % (count) | score | success diff vs ref (pts) [95% CI] | LLM calls vs ref % | agent input tokens vs ref % | "
          "uncached vs ref % | decode vs ref % | invalid commands / ep (vs ref) | step-limit timeouts (vs ref) | repairs R1/fuzzy/R2/R3/R4 | reader calls / reader tok per ep |\n"
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")


def append_notes(report_path):
    name = os.path.basename(report_path).replace(".md", ".notes.md")
    p = os.path.join(ITR, "reports/main", "notes", name)
    if os.path.exists(p):
        with open(report_path, "a") as f:
            f.write("\n" + open(p).read())


def realised(run):
    _, S = load_eps(run, steps=True)
    dec, reads, lens = 0, 0, []
    for steps in S.values():
        for s in steps:
            if s.get("p_hat") is None or s.get("forced"):
                continue
            dec += 1; reads += int(s.get("decision") == "read"); lens.append(s.get("L") or 0)
    return (reads / dec if dec else None), dec, lens
