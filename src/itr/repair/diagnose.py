import re

from itr.repair.ladder import args_of

DIAG_QUESTION = "Why can't the agent do '{cmd}' right now?"
DIAG_OPTIONS = ["the agent is not at the place the command needs",
                "the place or container is closed",
                "the object is not here",
                "the agent must first hold the object",
                "it is already done or has no effect",
                "the command is worded wrongly or names the wrong target",
                "the agent is already holding something and must put it down first",
                "none of these"]
LABELS = "abcdefhg"
TARGET_Q = "Is {obj} the kind of object the task asks for?"
TASK_OBJ = [re.compile(p) for p in (r"^look at (\w+) under", r"^examine the (\w+) with", r"^put (?:a|an|some|two) (?:clean |cool |hot )?(\w+) (?:in|on)\b",
                                    r"^(?:clean|cool|heat) some (\w+) and put", r"^find two (\w+) and put")]
ALF_PHRASE = re.compile(r"\b([a-z]+ \d+)\b")
PREP = re.compile(r"\b(?:from|in|on|into|onto|to|with|at)\b")
VERBS = re.compile(r"^\s*(?:go to|pick up|put down|look at|focus on|open door to|close door to|take|put|move|open|close|use|examine|clean|"
                   r"heat|cool|slice|toggle|activate|deactivate|connect|disconnect|pour|dunk|mix|eat|flush|read|wait|teleport to|click|search)\b\s*",
                   re.I)


def diag_question(cmd):
    return dict(qid="DIAG", id="DIAG", type="choice", text=DIAG_QUESTION.format(cmd=cmd), options=list(DIAG_OPTIONS), label="diagnosis")


def impossible(bench, act, holding=None):
    a = (act or "").strip().lower()
    bad = {"h"} if (bench != "alfworld" or not a.startswith("take") or not holding) else set()
    if bench == "webshop":
        return bad | {"b", "d"}
    if a.startswith("go to"):
        return bad | {"a", "b"}
    if a.startswith("open") or a.startswith("close"):
        return bad | {"b"}
    if a.startswith("take"):
        return bad | {"d"}
    return bad


def pick(bench, act, probs, holding=None):
    bad = impossible(bench, act, holding)
    q = [0.0 if LABELS[i] in bad else float(x) for i, x in enumerate(probs)]
    z = sum(q) or 1.0
    q = [x / z for x in q]
    j = max(range(len(q)), key=q.__getitem__)
    return LABELS[j], q[j], q


def related(act, admissible, k=12):
    fa = args_of(act)
    return [x for x in dict.fromkeys(admissible) if args_of(x) & fa][:k]


def diag_state(goal, thought, act, obs, rel, holding=None, bench=None):
    hold = f"\nThe agent is holding: {holding or 'nothing'}" if bench == "alfworld" else ""
    return (f"Task: {goal}\nAgent's thought: {thought or '(none)'}\nAgent's command (not possible right now): {act}{hold}\n"
            f"Current observation:\n{obs}\nAvailable commands that involve the same objects: {'; '.join(rel) if rel else '(none)'}")


def _short(s, n=4):
    w = (s or "").strip().strip(".").split()
    return " ".join(w[:n]) if w else "it"


def obj_place(bench, act):
    a = (act or "").strip()
    if bench == "webshop":
        m = re.match(r"^\s*(?:click|search)\s*\[(.*)\]\s*$", a, re.I | re.S)
        x = m.group(1).strip() if m else a
        return _short(x), "this page"
    if bench == "alfworld":
        ph = ALF_PHRASE.findall(a.lower())
        if ph:
            return ph[0], ph[-1]
    rest = VERBS.sub("", a.lower(), count=1)
    parts = PREP.split(rest, maxsplit=1)
    obj = _short(parts[0]) if parts and parts[0].strip() else _short(rest)
    place = _short(parts[1]) if len(parts) > 1 and parts[1].strip() else obj
    return obj, place


def suggestions(act, admissible, k=2):
    a = (act or "").strip().lower()
    if not a:
        return []
    verb = "go to" if a.startswith("go to") else a.split()[0]
    objs = ALF_PHRASE.findall(a)
    if not objs:
        return []
    out = [x for x in dict.fromkeys(admissible) if x.lower().startswith(verb + " ") and ALF_PHRASE.findall(x.lower())[:1] == objs[:1]
           and x.lower() != a]
    return out[:k]


def target_object(goal):
    g = (goal or "").strip().lower()
    for p in TASK_OBJ:
        m = p.search(g)
        if m:
            return m.group(1)
    return None


def note(bench, label, act, holding=None, sugg=None):
    obj, place = obj_place(bench, act)
    if label == "f" and sugg:
        return "(Not possible as worded. Possible: " + "; ".join(sugg[:2]) + ".)"
    return {"a": f"(Not possible yet: you are not at {place}.)",
            "b": f"(Not possible yet: {place} is closed.)",
            "c": f"(Not possible: {obj} is not here.)",
            "d": f"(Not possible yet: you must first hold {obj}.)",
            "e": "(No effect: already done or nothing to do.)",
            "f": "(Not a valid command here: check the wording.)",
            "h": f"(Not possible yet: you are holding {holding or 'something'}; put it down first.)"}.get(label)


def prerequisite(bench, label, act, admissible, page=None):
    adm = list(dict.fromkeys(admissible))
    a = (act or "").strip().lower()
    if bench == "webshop":
        if label == "a" and a.startswith("search[") and page not in (None, "init") and "click[Back to Search]" in adm:
            return "click[Back to Search]"
        return None
    if bench == "alfworld":
        for y in reversed(ALF_PHRASE.findall(a)):
            if label == "a" and f"go to {y}" in adm and not a.startswith("go to"):
                return f"go to {y}"
            if label == "b" and f"open {y}" in adm and not a.startswith("open"):
                return f"open {y}"
        return None
    words = args_of(a)
    if label == "a":
        c = [x for x in adm if x.startswith("go to ") and args_of(x) and args_of(x) <= words and not a.startswith("go to")]
        c += [x for x in adm if x.startswith("open door to ") and args_of(x) and args_of(x) <= words and a.startswith("go to")]
    else:
        c = [x for x in adm if (x.startswith("open door to ") or x.startswith("open ")) and args_of(x) and args_of(x) <= words
             and not a.startswith("open")]
    c = list(dict.fromkeys(c))
    return c[0] if len(c) == 1 else None


def oracle(bench, act, admissible):
    if bench != "alfworld":
        return None, None
    adm = set(admissible)
    a = (act or "").strip().lower()
    for y in reversed(ALF_PHRASE.findall(a)):
        if f"go to {y}" in adm and not a.startswith("go to"):
            return "a", y
        if f"open {y}" in adm and not a.startswith("open") and not a.startswith("go to"):
            return "b", y
    return None, None


def oracle_full(bench, act, admissible, holding=None):
    if bench != "alfworld":
        return None, None
    lab, y = oracle(bench, act, admissible)
    if lab:
        return lab, y
    a = (act or "").strip().lower()
    if a.startswith("go to"):
        ys = ALF_PHRASE.findall(a)
        if ys and any(ys[-1] in x.lower() for x in admissible):
            return "e", ys[-1]
    if a.startswith("take") and holding:
        return "h", holding
    if suggestions(act, admissible):
        return "f", None
    objs = ALF_PHRASE.findall(a)
    if objs and objs[0] != holding and not any(objs[0] in x.lower() for x in admissible):
        return "c", objs[0]
    return None, None


def done_first(pre, then=None):
    s = "(Done first: " + "; ".join(pre) + "."
    return s + (f" Then: {then}.)" if then else " Your command is still not possible.)")
