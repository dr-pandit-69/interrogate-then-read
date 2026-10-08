import math
from itr.common import content_words, ngrams

GEN_Q = ("G1", "G2", "G4", "G5", "G7")
ENV_Q = ("A1", "A2", "A3", "A4", "A5", "S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8", "W1", "W2", "W3", "W4", "W5", "W6", "W7", "D")
ACTION_TYPES = {
    "alfworld": ["go_to", "open", "close", "take", "put", "use", "examine", "clean", "heat", "cool", "inventory", "look", "other", "start"],
    "scienceworld": ["look_around", "look_at", "look_in", "read", "open", "close", "activate", "deactivate", "connect", "disconnect",
                     "use", "go_to", "teleport_to", "pick_up", "put_down", "move", "pour", "dunk", "mix", "eat", "flush", "focus_on",
                     "wait", "inventory", "task", "other", "start"],
    "webshop": ["search", "click_item", "click_option", "subpage", "navigate", "buy", "other", "start"],
}
GENERIC = ["conf_min", "conf_mean", "conf_max", "n_uncertain", "conflicts", "g3_max", "g3_mean", "g6_entropy", "g6_margin",
           "prev_action_lp", "top_eq_intent", "logL", "L_rel", "n_lines", "n_items", "t_rel", "consec_skips", "reads_so_far",
           "novelty", "has_digits", "n_numbers"]
ACTION_UNC = ["g6_entropy", "g6_margin", "prev_action_lp", "top_eq_intent"]
CONTEXT = ["logL", "L_rel", "n_lines", "n_items", "t_rel", "consec_skips", "reads_so_far", "novelty", "has_digits", "n_numbers"]


def _ent(p):
    return -sum(x * math.log(max(x, 1e-12)) for x in p)


def _margin(p):
    s = sorted(p, reverse=True)
    return s[0] - (s[1] if len(s) > 1 else 0.0)


def answer_features(questions, answers):
    f = {}
    confs, unc, g3 = [], 0, []
    by_q = {}
    for q, a in zip(questions, answers):
        p = a["probs"]
        mx = max(p)
        confs.append(mx)
        if q["type"] == "yesno":
            py = p[q["options"].index("yes")]
            if 0.2 <= py <= 0.8:
                unc += 1
        elif 0.2 <= mx <= 0.8:
            unc += 1
        if q["qid"] == "G3":
            g3.append(p[q["options"].index("yes")])
        by_q.setdefault(q["qid"], []).append((q, p))
    f["conf_min"] = min(confs) if confs else 1.0
    f["conf_mean"] = sum(confs) / len(confs) if confs else 1.0
    f["conf_max"] = max(confs) if confs else 1.0
    f["n_uncertain"] = unc
    f["g3_max"] = max(g3) if g3 else 0.0
    f["g3_mean"] = sum(g3) / len(g3) if g3 else 0.0

    def pyes(qid):
        if qid not in by_q:
            return None
        q, p = by_q[qid][0]
        return p[q["options"].index("yes")] if "yes" in q["options"] else None
    g1, g2, g4, g5 = pyes("G1"), pyes("G2"), pyes("G4"), pyes("G5")
    g7 = None
    if "G7" in by_q:
        q, p = by_q["G7"][0]
        g7 = max(range(len(p)), key=p.__getitem__) + 1
    c = 0
    c += int(g1 is not None and g2 is not None and g1 > 0.5 and g2 > 0.5)
    c += int(g5 is not None and g2 is not None and g5 > 0.5 and g2 > 0.5)
    c += int(g4 is not None and g7 is not None and g4 > 0.5 and g7 <= 2)
    c += int(g4 is not None and g7 is not None and g4 < 0.5 and g7 >= 4)
    f["conflicts"] = c
    for qid in GEN_Q + ENV_Q:
        if qid in by_q:
            ps = [p for _, p in by_q[qid]]
            f[f"{qid}_max"] = sum(max(p) for p in ps) / len(ps)
            f[f"{qid}_margin"] = sum(_margin(p) for p in ps) / len(ps)
            f[f"{qid}_ent"] = sum(_ent(p) for p in ps) / len(ps)
            f[f"{qid}_has"] = 1.0
            if by_q[qid][0][0]["type"] == "yesno":
                f[f"{qid}_pyes"] = sum(p[q["options"].index("yes")] for q, p in by_q[qid]) / len(ps)
        else:
            f[f"{qid}_max"] = f[f"{qid}_margin"] = f[f"{qid}_ent"] = 0.0
            f[f"{qid}_has"] = 0.0
        f.setdefault(f"{qid}_pyes", 0.0)
    if "G6" in by_q:
        q, p = by_q["G6"][0]
        f["g6_entropy"] = _ent(p) / math.log(len(p)) if len(p) > 1 else 0.0
        f["g6_margin"] = _margin(p)
        f["_g6_top"] = q["options"][max(range(len(p)), key=p.__getitem__)]
    else:
        f["g6_entropy"], f["g6_margin"], f["_g6_top"] = 1.0, 0.0, None
    return f


def context_features(env_name, obs, L, L_bar, t, T, consec_skips, reads_so_far, history_obs, prev_action_type,
                     prev_action_lp, prev_thought, g6_top):
    f = {}
    f["logL"] = math.log(max(L, 1))
    f["L_rel"] = L / max(L_bar, 1e-6)
    lines = [ln for ln in (obs or "").split("\n") if ln.strip()]
    f["n_lines"] = len(lines)
    items = sum(1 for ln in lines if ln.strip().startswith(("-", "*", "[", "\t", "a ", "A door"))) + (obs or "").count(", a ")
    f["n_items"] = items
    f["t_rel"] = t / max(T, 1)
    f["consec_skips"] = consec_skips
    f["reads_so_far"] = reads_so_far
    w = content_words(obs)
    g = ngrams(w, 3)
    best = 0.0
    if g:
        for h in history_obs[-20:]:
            hg = ngrams(content_words(h), 3)
            if hg:
                best = max(best, len(g & hg) / len(g))
    f["novelty"] = 1.0 - best
    nums = [x for x in (obs or "").replace(",", " ").split() if any(ch.isdigit() for ch in x)]
    f["has_digits"] = float(bool(nums))
    f["n_numbers"] = len(nums)
    f["prev_action_lp"] = prev_action_lp if prev_action_lp is not None else 0.0
    if g6_top and prev_thought:
        cw = set(content_words(g6_top))
        tw = set(content_words(prev_thought))
        f["top_eq_intent"] = float(bool(cw) and cw <= tw)
    else:
        f["top_eq_intent"] = 0.0
    for at in ACTION_TYPES[env_name]:
        f[f"at_{at}"] = float(prev_action_type == at)
    return f


def feature_names(env_name, subset="all"):
    names = ["conf_min", "conf_mean", "conf_max", "n_uncertain", "conflicts", "g3_max", "g3_mean"]
    for qid in GEN_Q + ENV_Q:
        names += [f"{qid}_max", f"{qid}_margin", f"{qid}_ent", f"{qid}_has", f"{qid}_pyes"]
    names += ["g6_entropy", "g6_margin", "prev_action_lp", "top_eq_intent", "logL", "L_rel", "n_lines", "n_items", "t_rel",
              "consec_skips", "reads_so_far", "novelty", "has_digits", "n_numbers"]
    names += [f"at_{a}" for a in ACTION_TYPES[env_name]]
    if subset == "generic":
        return list(GENERIC)
    if subset == "no_action_unc":
        return [n for n in names if n not in ACTION_UNC]
    if subset == "no_context":
        return [n for n in names if n not in CONTEXT and not n.startswith("at_")]
    if subset == "generic_questions":
        return [n for n in names if not any(n.startswith(q + "_") for q in ENV_Q)]
    return names
