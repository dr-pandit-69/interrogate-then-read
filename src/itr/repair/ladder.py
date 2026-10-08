import re
from rapidfuzz import fuzz
from itr.canonical import canon, norm, _alf_syn, _sci_syn
from itr.common import content_words

NONE_OPTION = "none of these"
R2_QUESTION = "Which available command carries out what the agent is trying to do next?"
MENU_QUESTION = "Which option carries out what the agent is trying to do?"
NUM_WORDS = {"zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6", "seven": "7", "eight": "8",
             "nine": "9", "ten": "10", "eleven": "11", "twelve": "12"}
ARTICLES = {"a", "an", "the"}
VERB_WORDS = set("go to take from put move in on into onto open close use examine clean heat cool with look around at inventory "
                 "pick up down activate deactivate connect disconnect pour dunk mix eat flush focus wait read teleport "
                 "click search task".split())


def r1_key(bench, a):
    a = (a or "").strip()
    if bench == "webshop":
        m = re.match(r"^\s*(search|click)\s*\[\s*(.*?)\s*\]\s*\.?\s*$", a, re.I | re.S)
        if m:
            arg = re.sub(r"\s+", " ", m.group(2)).strip().strip(".,;:'\"`").lower()
            return f"{m.group(1).lower()}[{arg}]"
        return re.sub(r"\s+", " ", a.lower())
    a = a.lower().strip("`")
    a = re.sub(r"[\"'`.,!?;:()\[\]]", " ", a)
    toks = [NUM_WORDS.get(w, w) for w in a.split() if w not in ARTICLES]
    a = " ".join(toks)
    return _alf_syn(a) if bench == "alfworld" else _sci_syn(a)


def is_admissible(bench, a, adm_canon, page):
    from itr.analysis.replay_validity import valid
    return bool(valid(bench, a, adm_canon, page))


def adm_canon_set(bench, admissible, page_type=None):
    if bench in ("fever", "toolqa", "hotpotqa", "kgqa", "medagent", "sweloc"):
        return None
    if bench == "webshop":
        if page_type == "init":
            return None
        return {canon("webshop", a) for a in admissible}
    f = _alf_syn if bench == "alfworld" else _sci_syn
    return {f(norm(a)) for a in admissible}


def r1(bench, proposed, admissible):
    k = r1_key(bench, proposed)
    hits = [x for x in admissible if r1_key(bench, x) == k]
    hits = list(dict.fromkeys(hits))
    return hits[0] if len(hits) == 1 else None


def verb_of(bench, a, action_type):
    if bench == "webshop":
        m = re.match(r"^\s*(search|click)\s*\[", a or "", re.I)
        return m.group(1).lower() if m else (a or "").split(" ")[0].lower()
    return action_type(a or "")


def fuzzy(bench, proposed, admissible, action_type, thr):
    v = verb_of(bench, proposed, action_type)
    k = r1_key(bench, proposed)
    best, bs = None, -1.0
    for x in admissible:
        if verb_of(bench, x, action_type) != v:
            continue
        s = fuzz.ratio(k, r1_key(bench, x))
        if s > bs:
            best, bs = x, s
    return (best, bs) if best is not None and bs >= thr else (None, bs)


def args_of(a):
    return set(w for w in content_words(a) if w not in VERB_WORDS)


def shortlist(bench, proposed, thought, admissible, k=8, page_type=None, extra=None):
    fa = args_of(proposed)
    ta = args_of(thought)
    pool = [x for x in dict.fromkeys(admissible) if not (bench == "webshop" and x.startswith("search["))]
    must, scored = [], []
    for x in pool:
        xa = args_of(x)
        s = 2.0 * len(xa & fa) + 1.0 * len(xa & ta) + fuzz.ratio(r1_key(bench, proposed), r1_key(bench, x)) / 1000.0
        if xa and xa <= fa:
            must.append((s, x))
        scored.append((s, x))
    out = [x for _, x in sorted(must, key=lambda t: -t[0])][:k]
    if bench == "webshop" and (proposed or "").lower().startswith("search[") and page_type not in (None, "init"):
        if "click[Back to Search]" in pool and "click[Back to Search]" not in out:
            out = (["click[Back to Search]"] + out)[:k]
    for extra_c in (extra or []):
        if extra_c in pool and extra_c not in out and len(out) < k:
            out.append(extra_c)
    for _, x in sorted(scored, key=lambda t: -t[0]):
        if len(out) >= k:
            break
        if x not in out:
            out.append(x)
    return out


def is_terminal(bench, a):
    if bench in ("medagent",):
        from itr.benchmarks.registry import mod
        return bool(mod(bench).is_terminal((a or "").strip()))
    a = (a or "").strip().lower()
    if bench == "webshop":
        return a == "click[buy now]"
    if bench == "scienceworld":
        return a.startswith("focus on")
    if bench in ("fever", "toolqa", "hotpotqa"):
        return a.startswith("finish[") or a.startswith("finish [")
    return False


def r2_state(goal, thought, failed, obs):
    return (f"Task: {goal}\nAgent's thought: {thought or '(none)'}\nAgent's command (not available here): {failed}\n"
            f"Current observation:\n{obs}")


def r2_question(options):
    return dict(qid="R2", id="R2", type="choice", text=R2_QUESTION, options=list(options) + [NONE_OPTION], label="repair")


def menu_state(goal, thought, command, menu_text):
    return f"Task: {goal}\nAgent's thought: {thought or '(none)'}\nAgent's command: {command}\nThe environment asks:\n{menu_text}"


def parse_menu(menu_text):
    opts = []
    for ln in (menu_text or "").splitlines():
        m = re.match(r"^\s*(\d+)\s*:\s*(.+?)\s*$", ln)
        if m:
            opts.append((int(m.group(1)), m.group(2)))
    return opts


def executed_message(cmd):
    return f"(Your command was not available; executed: {cmd}.)"


def list_message(cmds, header="Commands available here (most relevant first)"):
    return f"{header}: " + "; ".join(cmds)
