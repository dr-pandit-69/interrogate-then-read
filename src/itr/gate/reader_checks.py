import math, random
from itr.common import content_words, ngrams, stable_seed, ntok
from itr.gate.features import ACTION_TYPES

YN = ["yes", "no"]


def applicable_expects(expects, pos):
    return [(i, q, a) for (i, q, a) in (expects or []) if i is None or i == pos - 1]


def build_checks(goal, prev_action, planned, alternatives, expects, pos, seed_parts=()):
    qs = []
    for k, (i, q, a) in enumerate(applicable_expects(expects, pos)):
        qs.append(dict(qid="E", id=f"E{k}", type="yesno", text=q, options=list(YN), label=f"expected {a}", expected=a, eidx=i))
    if prev_action:
        qs.append(dict(qid="G1", id="G1", type="yesno", text=f'Did the last action "{prev_action}" have its intended effect?',
                       options=list(YN), label="effect ok"))
    qs.append(dict(qid="G2", id="G2", type="yesno", text="Does the observation report an error, an invalid action, or that nothing happened?",
                   options=list(YN), label="error"))
    qs.append(dict(qid="G5", id="G5", type="yesno", text="Does the observation suggest that the task is complete?", options=list(YN),
                   label="task done"))
    alts = [a for a in (alternatives or []) if a and a != planned][:3]
    if planned and alts:
        opts = [planned] + alts
        rng = random.Random(stable_seed("v2ch", *seed_parts))
        perm = list(range(len(opts)))
        rng.shuffle(perm)
        qs.append(dict(qid="CH", id="CH", type="choice", text="Which of these next actions is best supported by the observation?",
                       options=[opts[j] for j in perm], label="best next", planned_index=perm.index(0)))
    return qs


def reader_state(goal, prev_action, obs):
    return f"Goal: {goal}\nPrevious action: {prev_action or 'none (episode start)'}\nObservation:\n{obs}"


def reader_payload(qs):
    return [{"id": q["id"], "type": q["type"], "text": q["text"], "options": q["options"], "label": q.get("label"), "qid": q["qid"]} for q in qs]


def check_features(bench, qs, probs, obs, pos, planned_type, history_obs=(), planned_lp=None):
    f = {}
    ex = []
    g = {}
    ch = None
    for q, p in zip(qs, probs):
        if q["qid"] == "E":
            ex.append(p[q["options"].index(q["expected"])])
        elif q["qid"] in ("G1", "G2", "G5"):
            g[q["qid"]] = p[q["options"].index("yes")]
        elif q["qid"] == "CH":
            pi = q["planned_index"]
            others = [x for j, x in enumerate(p) if j != pi]
            ch = (p[pi], p[pi] - (max(others) if others else 0.0), float(p[pi] >= max(p)))
    f["n_exp"] = len(ex)
    f["has_exp"] = float(bool(ex))
    f["exp_min"] = min(ex) if ex else 1.0
    f["exp_mean"] = sum(ex) / len(ex) if ex else 1.0
    f["exp_viol"] = float(any(x < 0.5 for x in ex))
    f["g1_yes"] = g.get("G1", 1.0)
    f["g2_yes"] = g.get("G2", 0.0)
    f["g5_yes"] = g.get("G5", 0.0)
    f["has_ch"] = float(ch is not None)
    f["ch_p"], f["ch_margin"], f["ch_top"] = ch if ch else (1.0, 1.0, 1.0)
    f["pos"] = pos
    f["since_call"] = pos - 1
    L = ntok(obs or "")
    f["logL"] = math.log(max(L, 1))
    w = content_words(obs or "")
    gr = ngrams(w, 3)
    best = 0.0
    if gr:
        for h in list(history_obs)[-20:]:
            hg = ngrams(content_words(h), 3)
            if hg:
                best = max(best, len(gr & hg) / len(gr))
    f["novelty"] = 1.0 - best
    f["has_digits"] = float(any(ch_.isdigit() for ch_ in (obs or "")))
    for t in ACTION_TYPES[bench]:
        f[f"type_{t}"] = float(planned_type == t)
    f["planned_lp"] = planned_lp if planned_lp is not None else 0.0
    rules = []
    if f["g2_yes"] > 0.5:
        rules.append("p_error")
    if f["exp_viol"]:
        rules.append("expectation_violated")
    return f, rules


BASE_FEATURES = ["n_exp", "has_exp", "exp_min", "exp_mean", "exp_viol", "g1_yes", "g2_yes", "g5_yes", "has_ch", "ch_p", "ch_margin",
                 "ch_top", "pos", "since_call", "logL", "novelty", "has_digits"]


def feature_names(bench, with_lp=False):
    return BASE_FEATURES + [f"type_{t}" for t in ACTION_TYPES[bench]] + (["planned_lp"] if with_lp else [])


def _short(s, n=40):
    s = " ".join(str(s or "").split())
    return s if len(s) <= n else s[: n - 3] + "..."


def _fp(p):
    s = f"{p:.2f}"
    return s[1:] if s.startswith("0") else s


def render_closed_loop_card(obs_id, source_action, L, qs, probs, k=3, max_tokens=40):
    head = f"[obs {obs_id} | {_short(source_action or 'start', 40)} | {L} tok]"
    items = []
    for q, p in zip(qs, probs):
        if q["type"] == "yesno":
            py = p[q["options"].index("yes")]
            ans, conf = ("yes", py) if py >= 0.5 else ("no", 1 - py)
            lab = {"G1": "effect ok", "G2": "error", "G5": "task done"}.get(q["qid"]) or _short(q["text"].rstrip("?"), 40) + "?"
            items.append((abs(py - 0.5) + (0.001 if q["qid"] == "E" else 0.0), f"{lab}: {ans} {_fp(conf)}"))
        else:
            j = max(range(len(p)), key=p.__getitem__)
            items.append((p[j] - 0.5 + 0.0005, f"best next: {_short(q['options'][j], 40)} {_fp(p[j])}"))
    items.sort(key=lambda x: -x[0])
    parts = []
    for _, s in items:
        cand = head + "\n" + " | ".join(parts + [s])
        if parts and ntok(cand) > max_tokens:
            continue
        parts.append(s)
        if len(parts) >= k:
            break
    return head + "\n" + " | ".join(parts)
