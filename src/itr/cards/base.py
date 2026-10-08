import re
from itr.common import ntok


def fmt_p(p):
    s = f"{p:.2f}"
    return s[1:] if s.startswith("0") else s


def header_of(obs, max_words=12):
    first = ""
    for ln in (obs or "").split("\n"):
        ln = ln.strip()
        if ln and not ln.startswith("-="):
            first = ln
            break
    m = re.match(r"^(.+?[.!?])(\s|$)", first)
    if m:
        first = m.group(1)
    w = first.split()
    return " ".join(w[:max_words]) + (" ..." if len(w) > max_words else "")


def _short(s, n=40):
    s = str(s)
    return s if len(s) <= n else s[:n - 3] + "..."


def render_card(obs_id, source_action, L, obs, questions, answers):
    src = _short(source_action or "start", 48)
    head = f"[obs {obs_id} | {src} | {L} tok | {header_of(obs)}]"
    parts, best = [], None
    for q, a in zip(questions, answers):
        p = a["probs"]
        order = sorted(range(len(p)), key=lambda i: -p[i])
        j = order[0]
        if q["qid"] == "G6":
            c = [f"{_short(q['options'][i], 40)} {fmt_p(p[i])}" for i in order[:2]]
            best = "best next: " + ", ".join(c)
            continue
        if q["type"] == "score":
            ans = str(j + 1)
        else:
            ans = _short(q["options"][j], 40)
        parts.append(f"{q['label']}: {ans} {fmt_p(p[j])}")
    if best:
        parts.append(best)
    return head + "\n" + " | ".join(parts)


def answer_stats(questions, answers):
    out = []
    for q, a in zip(questions, answers):
        p = a["probs"]
        j = max(range(len(p)), key=p.__getitem__)
        out.append((q["id"], q["options"][j], p[j]))
    return out
