import re
from rapidfuzz import fuzz, process
from itr.common import content_words

ARTICLES = {"a", "an", "the"}


def norm(a):
    a = (a or "").lower().strip()
    a = re.sub(r"\s+", " ", a)
    return " ".join(w for w in a.split(" ") if w not in ARTICLES).strip()


def _alf_syn(a):
    m = re.match(r"^put (.+?) (?:in|on|in/on|into|onto|to) (.+)$", a)
    if m:
        return f"move {m.group(1)} to {m.group(2)}"
    return a


def _sci_syn(a):
    a = re.sub(r"^(put|place) (.+?) (in|into|on) (.+)$", r"move \2 to \4", a)
    a = re.sub(r"^(walk|move) to (.+)$", r"go to \2", a)
    a = re.sub(r"^pick (.+?) up$", r"pick up \1", a)
    return a


def canon(env_name, action, admissible=None):
    a = norm(action)
    m = re.match(r"^read\s*\(\s*(\d+)\s*\)$", a)
    if m:
        return f"read({int(m.group(1))})"
    if env_name in ("medagent",):
        from itr.benchmarks.registry import mod
        return mod(env_name).canon(action)
    if env_name == "webshop":
        if a.startswith("search[") and a.endswith("]"):
            return "search:" + " ".join(sorted(set(content_words(a[7:-1]))))
        if a.startswith("click[") and a.endswith("]"):
            return "click:" + a[6:-1].strip()
        return a
    if env_name == "alfworld":
        a = _alf_syn(a)
    elif env_name == "scienceworld":
        a = _sci_syn(a)
    if admissible:
        cands = {}
        for x in admissible:
            nx = norm(x)
            nx = _alf_syn(nx) if env_name == "alfworld" else _sci_syn(nx)
            cands[nx] = x
        if a in cands:
            return a
        best = process.extractOne(a, list(cands), scorer=fuzz.ratio)
        if best and best[1] >= 90:
            return best[0]
    return a
