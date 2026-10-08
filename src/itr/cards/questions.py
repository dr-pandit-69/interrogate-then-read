import random, re
from itr.common import content_words, stable_seed

M_BUDGET = 12
K_G6 = 8
RELEVANCE_LEVELS = ["not relevant", "slightly relevant", "somewhat relevant", "relevant", "highly relevant"]
GENERIC_IDS = ("G1", "G2", "G3", "G4", "G5", "G6", "G7")
CHECKABLE = {"G1", "G2", "G3", "G5", "A1", "A2", "A3", "A4", "S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8", "W2", "W3", "W4", "W5"}
ALF_OPENABLE = {"cabinet", "drawer", "fridge", "microwave", "safe", "box"}


def Q(qid, qtype, text, options, label, key=None):
    return dict(qid=qid, id=f"{qid}:{key}" if key else qid, type=qtype, text=text, options=list(options), label=label)


def _rank_by_overlap(actions, ents, k, obs=""):
    ew = set(w for e in ents for w in content_words(e))
    ow = set(content_words(obs))
    scored = []
    for i, a in enumerate(actions):
        aw = set(content_words(a))
        scored.append((-(2 * len(aw & ew) + len(aw & ow)), i, a))
    scored.sort()
    out = []
    for _, _, a in scored:
        if a not in out:
            out.append(a)
        if len(out) >= k:
            break
    return out


def generic_questions(ctx):
    qs = []
    a = ctx.get("prev_action")
    if a:
        qs.append(Q("G1", "yesno", f'Did the last action "{a}" have its intended effect?', ["yes", "no"], "effect ok"))
    qs.append(Q("G2", "yesno", "Does the observation report an error, an invalid action, or that nothing happened?", ["yes", "no"], "error"))
    for e in ctx.get("entities", [])[:3]:
        qs.append(Q("G3", "yesno", f"Does the observation mention {e} (or something that could be {e})?", ["yes", "no"], f"mentions {e}", key=e))
    qs.append(Q("G4", "yesno", "Does the observation contain information needed for the next step toward the goal?", ["yes", "no"], "needed info"))
    qs.append(Q("G5", "yesno", "Does the observation suggest that the task is complete?", ["yes", "no"], "task done"))
    cands = _rank_by_overlap(ctx.get("admissible") or [], ctx.get("entities", []), K_G6, ctx.get("obs", ""))
    if len(cands) >= 2:
        qs.append(Q("G6", "choice", "Which of these next actions is best supported by the observation?", cands, "best next"))
    qs.append(Q("G7", "score", "How relevant is this observation to the goal?", RELEVANCE_LEVELS, "relevance"))
    return qs


_ALF_GOAL = [
    (r"^put a clean (\w+) in (\w+)", "clean"), (r"^put a hot (\w+) in (\w+)", "heat"), (r"^put a cool (\w+) in (\w+)", "cool"),
    (r"^clean some (\w+) and put it in (\w+)", "clean"), (r"^heat some (\w+) and put it in (\w+)", "heat"),
    (r"^cool some (\w+) and put it in (\w+)", "cool"), (r"^put two (\w+) in (\w+)", None), (r"^find two (\w+) and put them in (\w+)", None),
    (r"^put some (\w+) on (\w+)", None), (r"^put an? (\w+) in (\w+)", None), (r"^put an? (\w+) on (\w+)", None),
    (r"^(?:look at|examine) (?:the )?(\w+) (?:with|under) the (\w+)", "light")]


def parse_alf_goal(goal):
    g = goal.lower().strip().rstrip(".")
    for pat, kind in _ALF_GOAL:
        m = re.match(pat, g)
        if m:
            return dict(obj=m.group(1), target=m.group(2), kind=kind)
    return dict(obj=None, target=None, kind=None)


def _alf_rec(action):
    m = re.match(r"^(?:go to|open|close|examine) (\w+ \d+)$", action or "")
    return m.group(1) if m else None


def alfworld_questions(ctx, state):
    g = parse_alf_goal(ctx["goal"])
    obj, kind = g["obj"], g["kind"]
    a = (ctx.get("prev_action") or "").lower()
    qs = []
    if obj:
        qs.append(Q("A1", "yesno", f"Is there a {obj} here?", ["yes", "no"], f"{obj} here", key=obj))
    rec = _alf_rec(a)
    if rec and rec.split()[0] in ALF_OPENABLE:
        qs.append(Q("A2", "yesno", f"Is the {rec} closed?", ["yes", "no"], f"{rec} closed", key=rec))
    if obj and re.match(r"^(take|put|move|clean|heat|cool|use)", a):
        qs.append(Q("A3", "yesno", f"Are you now holding {obj}?", ["yes", "no"], f"holding {obj}", key=obj))
    if obj and kind in ("clean", "heat", "cool") and re.match(r"^(clean|heat|cool|take|put|move)", a):
        adj = {"clean": "clean", "heat": "hot", "cool": "cool"}[kind]
        qs.append(Q("A4", "yesno", f"Is the {obj} now {adj}?", ["yes", "no"], f"{obj} {adj}", key=f"{obj}:{adj}"))
    unvisited = [r for r in state.get("receptacles", []) if r not in state.get("visited", set())]
    if obj and len(unvisited) >= 2 and (a.startswith("go to") or a.startswith("open") or not a):
        qs.append(Q("A5", "choice", f"Where should you look next for {obj}?", unvisited[:K_G6], f"look next for {obj}", key=obj))
    return qs


SCI_STATE_TASKS = ("boil", "melt", "freeze", "change-the-state-of-matter-of")
SCI_THERMO_TASKS = ("use-thermometer", "measure-melting-point-known-substance", "measure-melting-point-unknown-substance", "boil", "melt", "freeze")
SCI_LIFE_TASKS = ("identify-life-stages-1", "identify-life-stages-2")
THERMO_BINS = ["below 0 degrees celsius", "0 to 50 degrees celsius", "50 to 100 degrees celsius", "above 100 degrees celsius", "no reading"]
LIFE_STAGES = ["seed", "seedling", "adult", "reproducing", "egg", "juvenile", "larva", "pupa", "dead"]


def _sci_obj(action, verbs):
    for v in verbs:
        if action.startswith(v + " "):
            return action[len(v) + 1:].split(" to ")[0].split(" in ")[0].split(" on ")[0].strip()
    return None


def sciworld_questions(ctx, state):
    task = state.get("task", "")
    ents = ctx.get("entities", [])
    a = (ctx.get("prev_action") or "").lower()
    obs = ctx.get("obs", "")
    qs = []
    target = ents[0] if ents else None
    if target and (a.startswith(("go to", "teleport to", "look around", "open")) or not a):
        qs.append(Q("S1", "yesno", f"Is {target} in this room?", ["yes", "no"], f"{target} in room", key=target))
    doors = re.findall(r"A door to the ([\w ]+?) \(", obs)
    locs = [e for e in ents if any(e.lower() in d for d in doors)]
    if doors and locs:
        qs.append(Q("S2", "choice", f"Which door leads toward {locs[0]}?", [f"door to {d}" for d in doors[:K_G6 - 1]] + ["none"],
                    f"door to {locs[0]}", key=locs[0]))
    c = _sci_obj(a, ["open", "close", "look at", "look in"])
    if c and any(w in c for w in ("fridge", "freezer", "oven", "cupboard", "drawer", "door", "box", "closet", "stove", "furnace")):
        qs.append(Q("S3", "yesno", f"Is the {c} door closed?", ["yes", "no"], f"{c} closed", key=c))
    if task.startswith(SCI_STATE_TASKS) and target:
        qs.append(Q("S4", "choice", f"What state is {target} in?", ["solid", "liquid", "gas", "unknown"], f"{target} state", key=target))
    if task.startswith(SCI_THERMO_TASKS) and "thermometer" in a:
        qs.append(Q("S5", "choice", "What does the thermometer read?", THERMO_BINS, "thermometer"))
    d = _sci_obj(a, ["activate", "deactivate"])
    if d:
        qs.append(Q("S6", "yesno", f"Is the {d} activated?", ["yes", "no"], f"{d} on", key=d))
    o = _sci_obj(a, ["pick up", "put down", "move", "pour", "dunk"])
    if o:
        qs.append(Q("S7", "yesno", f"Is {o} in your inventory?", ["yes", "no"], f"{o} in inventory", key=o))
    if task.startswith(SCI_LIFE_TASKS) and target:
        qs.append(Q("S8", "choice", f"Which life stage is the {target} in?", LIFE_STAGES, f"{target} stage", key=target))
    return qs


def webshop_budget(goal):
    m = re.search(r"price lower than ([\d.]+) dollars", goal)
    return float(m.group(1)) if m else None


def webshop_questions(ctx, state):
    ents = ctx.get("entities", [])
    page = state.get("page_type")
    qs = []
    b = webshop_budget(ctx["goal"])
    if page == "search":
        asins = state.get("asins", [])[:10]
        if asins:
            qs.append(Q("W1", "choice", "Which result best matches the instruction?", asins + ["none"], "best result"))
            if ents:
                qs.append(Q("W2", "yesno", f"Does any listed result satisfy all of: {', '.join(ents)}?", ["yes", "no"], "result fits all"))
            if b:
                qs.append(Q("W3", "yesno", f"Is the price of the best-matching item below {b:.2f} dollars?", ["yes", "no"], f"price < {b:g}"))
            qs.append(Q("W7", "yesno", "Is it worth opening the next results page?", ["yes", "no"], "next page worth"))
    elif page in ("item", "item_sub"):
        if b:
            qs.append(Q("W3", "yesno", f"Is the price of the best-matching item below {b:.2f} dollars?", ["yes", "no"], f"price < {b:g}"))
        for e in ents[:3]:
            qs.append(Q("W4", "yesno", f"Does this product have {e}?", ["yes", "no"], f"has {e}", key=e))
        qs.append(Q("W6", "yesno", "Is this the right product type?", ["yes", "no"], "right type"))
        opt_types = {}
        for o, t in (state.get("option_types") or {}).items():
            opt_types.setdefault(t, []).append(o)
        for t, opts in list(opt_types.items())[:2]:
            if len(opts) >= 2:
                qs.append(Q("W5", "choice", f"Which {t} matches the instruction?", opts[:K_G6], f"{t}", key=t))
    return qs


def declared_questions(asks):
    return [Q("D", "yesno", q.strip().rstrip("?") + "?", ["yes", "no"], f"asked: {q.strip()[:40]}", key=str(i)) for i, q in enumerate(asks[:2])]


ENV_TEMPLATES = {"alfworld": alfworld_questions, "scienceworld": sciworld_questions, "webshop": webshop_questions}


def build_questions(env_name, ctx, state, asks=(), generic_only=False, seed_parts=()):
    qs = generic_questions(ctx)
    if not generic_only:
        qs += ENV_TEMPLATES[env_name](ctx, state)
    qs += declared_questions(list(asks))
    seen, out = set(), []
    for q in qs:
        if q["id"] in seen:
            continue
        seen.add(q["id"])
        opts = list(dict.fromkeys(q["options"]))
        if len(opts) < 2:
            continue
        q["canon_options"] = opts
        if q["type"] == "choice":
            rng = random.Random(stable_seed(*seed_parts, q["id"], q["text"]))
            perm = list(range(len(opts))); rng.shuffle(perm)
            q["options"] = [opts[i] for i in perm]; q["perm"] = perm
        else:
            q["options"] = opts; q["perm"] = list(range(len(opts)))
        q["checkable"] = q["qid"] in CHECKABLE
        out.append(q)
        if len(out) >= M_BUDGET:
            break
    return out


def _has(word, text):
    return bool(word) and re.search(r"\b" + re.escape(word.lower()), (text or "").lower()) is not None


def ground_truth(env_name, q, obs, step_res, facts, goal, state):
    qid = q["qid"]
    yes = lambda b: "yes" if b else "no"
    try:
        if qid == "G1":
            return yes(not step_res.get("invalid", False))
        if qid == "G2":
            return yes(bool(step_res.get("invalid", False)))
        if qid == "G3":
            e = q["id"].split(":", 1)[1]
            words = [w for w in content_words(e) if len(w) >= 3]
            low = (obs or "").lower()
            stem = lambda w: w if len(w) <= 4 else w[:-1]
            return yes(bool(words) and all(stem(w) in low for w in words))
        if qid == "G5":
            return yes(bool(step_res.get("success", False)))
        if env_name == "alfworld":
            key = q["id"].split(":", 1)[1] if ":" in q["id"] else ""
            if qid == "A1":
                return yes(any(o.split()[0] == key for o in facts.get("visible_objects", [])))
            if qid == "A2":
                return yes(key in facts.get("openable", []) and key not in facts.get("opened", []))
            if qid == "A3":
                return yes(any(o.split()[0] == key for o in facts.get("held", [])))
            if qid == "A4":
                obj, adj = key.split(":")
                lst = facts.get({"clean": "clean", "hot": "hot", "cool": "cool"}[adj], [])
                return yes(any(o.split()[0] == obj for o in lst))
        if env_name == "scienceworld":
            key = q["id"].split(":", 1)[1] if ":" in q["id"] else ""
            objs = facts.get("objects", [])
            if qid == "S1":
                return yes(any(_has(w, " | ".join(objs)) for w in content_words(key)[-1:]))
            if qid == "S2":
                doors = [o for o in q["canon_options"] if o != "none"]
                hit = [d for d in doors if key.lower() in d]
                return hit[0] if hit else "none"
            if qid == "S3":
                cl = [o for o in facts.get("closed", []) if key in o]
                op = [o for o in facts.get("opened", []) if key in o]
                return "yes" if cl and not op else ("no" if op else None)
            if qid == "S4":
                st = [v for k, v in facts.get("states", {}).items() if key in k]
                return st[0] if st and st[0] in ("solid", "liquid", "gas") else None
            if qid == "S5":
                m = re.search(r"temperature of (-?[\d.]+) degrees", obs or "")
                if not m:
                    return "no reading"
                t = float(m.group(1))
                return THERMO_BINS[0] if t < 0 else THERMO_BINS[1] if t < 50 else THERMO_BINS[2] if t <= 100 else THERMO_BINS[3]
            if qid == "S6":
                if any(key in o for o in facts.get("active", [])):
                    return "yes"
                if any(key in o for o in facts.get("inactive", [])):
                    return "no"
                return None
            if qid == "S7":
                return yes(any(key in o or o in key for o in facts.get("inventory", [])))
            if qid == "S8":
                st = [v for k, v in facts.get("stages", {}).items() if key in k and v]
                return st[0] if st and st[0] in LIFE_STAGES else None
        if env_name == "webshop":
            gi = state.get("goal_info") or {}
            if qid == "W2":
                return yes(gi.get("asin") in (facts.get("asins") or []))
            if qid == "W3":
                return None
            if qid == "W4":
                return None
            if qid == "W5":
                go = [o.lower() for o in (gi.get("goal_options") or [])]
                hit = [o for o in q["canon_options"] if o.lower() in go]
                return hit[0] if hit else None
    except Exception:
        return None
    return None
