import math, re
from itr.common import ntok, content_words
from itr.cards.typed import Gate
HEAD_RE = re.compile(r"^\s*(=+)\s*(.*?)\s*\1\s*$")
SENT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")


def sentences(text):
    out = []
    for para in text.split("\n"):
        para = para.strip()
        if not para or HEAD_RE.match(para):
            continue
        out += [s.strip() for s in SENT_RE.split(para) if s.strip()]
    return out


Q_SUP = "Does this page contain evidence that SUPPORTS the claim?"
Q_REF = "Does this page contain evidence that REFUTES the claim?"
Q_SUBJ = "Is this page about the claim's main subject?"
Q_SENT = "Which sentence is most relevant to the claim?"
Q_ANS = "Does this output contain the answer to the question?"
Q_HANS = "Does this page contain the answer to the question?"
Q_HENT = "Does it mention an entity the question still needs?"
Q_HSUBJ = "Is this page about an entity in the question?"
Q_HSENT = "Which sentence is most relevant to the question?"
Q_ERR = "Is this output empty or an error?"
Q_LINE = "Which line or passage is most relevant to the question?"


def _yn(qid, text):
    return dict(qid=qid, id=qid, type="yesno", text=text, options=["yes", "no"], label=qid)


def _choice(qid, text, opts):
    return dict(qid=qid, id=qid, type="choice", text=text, options=list(opts), label=qid)


def lexical_rank(cands, query, k):
    q = set(content_words(query))
    scored = [(len(q & set(content_words(c))), -i, c) for i, c in enumerate(cands)]
    scored.sort(reverse=True)
    return [c for _, _, c in scored[:k]]


def _ent(p):
    return -sum(x * math.log(max(x, 1e-12)) for x in p)


def _clip(s, n=60):
    w = s.split()
    return " ".join(w[:n]) + (" …" if len(w) > n else "")


def fever_parts(ep, o):
    text = o["text"]
    m = re.match(r"^\[Page: (.*?)\]\n?", text)
    title = m.group(1) if m else None
    body = text[m.end():] if m else text
    heads = [h.group(2) for h in (HEAD_RE.match(ln) for ln in body.split("\n")) if h][:8]
    sents = lexical_rank(sentences(body), ep.goal, 20) if title else []
    return title, heads, sents


TABLE_TOOLS = ("LoadDB", "FilterDB", "GetValue", "SQLInterpreter")
RETR_TOOLS = ("RetrieveAgenda", "RetrieveScirex")
GRAPH_TOOLS = ("LoadGraph", "NeighbourCheck", "NodeCheck", "EdgeCheck")


def tool_of(src):
    m = re.match(r"^\s*(\w+)\s*\[", src or "")
    return m.group(1) if m else None


def clip_src(src, n=8):
    m = re.match(r"^\s*(\w+)\s*\[(.*?)\]?\s*$", src or "", re.S)
    if not m:
        w = (src or "start").split()
        return " ".join(w[:n]) + (" …" if len(w) > n else "")
    w = m.group(2).split()
    return f"{m.group(1)}[{' '.join(w[:n])}{' …' if len(w) > n else ''}]"


def _passage_head(ln, n=6):
    x = re.sub(r"^(sub)*section\s*:\s*", "", ln.strip())
    w = x.split()
    return " ".join(w[:n]) + (" …" if len(w) > n else "")


def toolqa_parts(ep, o):
    import ast
    text = o["text"]
    lines = [ln.strip() for ln in text.split("\n") if ln.strip()]
    tool = tool_of(o.get("source"))
    meta = []
    if tool in TABLE_TOOLS:
        cols = []
        if tool == "LoadDB":
            m = re.search(r"including the following columns: (.*?)\.\s*$", text, re.S)
            if m:
                cols = [c.strip() for c in m.group(1).split(",") if c.strip()]
        elif tool == "SQLInterpreter":
            meta.append(f"rows: {len([ln for ln in lines if not ln.startswith('[… truncated')])}")
            if lines and ": " in lines[0]:
                cols = [kv.split(": ", 1)[0] for kv in lines[0].split(", ") if ": " in kv][:20]
        elif tool == "FilterDB":
            m = re.search(r"\((\d+) rows?\)", text)
            if m:
                meta.append(f"rows: {m.group(1)}")
                cols = list(getattr(ep.env, "columns", None) or [])
        elif tool == "GetValue":
            body = [ln for ln in lines if not ln.startswith("[… truncated")]
            meta.append(f"values: {len(body[0].split(', ')) if len(body) == 1 else len(body)}")
        if cols:
            meta.append("columns: " + ", ".join(cols[:20]) + (" …" if len(cols) > 20 else ""))
    elif tool in RETR_TOOLS:
        ps = [ln for ln in lines if not ln.startswith("[… truncated")]
        meta.append(f"passages: {len(ps)}" + (" (" + " | ".join(_passage_head(ln) for ln in ps[:5]) + ")" if ps else ""))
    elif tool in GRAPH_TOOLS and tool != "LoadGraph":
        try:
            v = ast.literal_eval(text.strip())
        except Exception:
            v = None
        if tool == "NeighbourCheck":
            n = len(v) if isinstance(v, list) else (text.count("', '") + 1 if text.strip().startswith("[") and text.strip() != "[]" else 0)
            meta.append(f"nodes: {n}")
        else:
            meta.append(("nodes: 1" if tool == "NodeCheck" else "edges: 1") + (f"; fields: {', '.join(map(str, list(v)[:10]))}" if isinstance(v, dict) else ""))
    if not meta:
        meta.append(f"lines: {len(lines)}")
    cands = lexical_rank(lines, ep.goal, 30)
    return lines, meta, cands


def build_card(ep, o, src, qs, probs, budget):
    if ep.env_name in ("fever", "hotpotqa"):
        title, heads, sents = fever_parts(ep, o)
        head = f"[obs {o['id']} | {clip_src(src)} | {o['L']} tokens | {title or 'no page'}" + (f"; sections: {', '.join(heads)}]" if heads else "]")
        ans = {q["qid"]: p for q, p in zip(qs, probs)}
        parts = []
        if "SENT" in ans:
            p = ans["SENT"]
            top = sorted(range(len(sents)), key=lambda i: -p[i])[:3]
            parts += [f"\"{_clip(sents[i])}\" ({p[i]:.2f})" for i in top]
        labs = ((("SUP", "supports claim"), ("REF", "refutes claim"), ("SUBJ", "main subject")) if ep.env_name == "fever" else
                (("ANS", "contains answer"), ("ENT", "mentions needed entity"), ("SUBJ", "about question entity")))
        for qid, lab in labs:
            if qid in ans:
                y = ans[qid][0]
                parts.append(f"{lab}: {'yes' if y >= 0.5 else 'no'} {max(y, 1 - y):.2f}")
    else:
        lines, meta, cands = toolqa_parts(ep, o)
        head = f"[obs {o['id']} | {clip_src(src)} | {o['L']} tokens" + (f" | {'; '.join(meta)}]" if meta else "]")
        ans = {q["qid"]: p for q, p in zip(qs, probs)}
        parts = []
        if "LINE" in ans:
            p = ans["LINE"]
            top = sorted(range(len(cands)), key=lambda i: -p[i])[:5]
            parts += [f"\"{_clip(cands[i], 40)}\" ({p[i]:.2f})" for i in top]
        for qid, lab in (("ANS", "contains answer"), ("ERR", "empty/error")):
            if qid in ans:
                y = ans[qid][0]
                parts.append(f"{lab}: {'yes' if y >= 0.5 else 'no'} {max(y, 1 - y):.2f}")
    card = head
    for prt in parts:
        if ntok(card + " " + prt) > budget:
            continue
        card += " " + prt
    return card


def lexical_card(ep, o, src, budget):
    if ep.env_name in ("fever", "hotpotqa"):
        title, heads, sents = fever_parts(ep, o)
        head = f"[obs {o['id']} | {clip_src(src)} | {o['L']} tokens | {title or 'no page'}" + (f"; sections: {', '.join(heads)}]" if heads else "]")
        parts = [f"\"{_clip(x)}\"" for x in sents[:3]]
    else:
        lines, meta, cands = toolqa_parts(ep, o)
        head = f"[obs {o['id']} | {clip_src(src)} | {o['L']} tokens" + (f" | {'; '.join(meta)}]" if meta else "]")
        parts = [f"\"{_clip(x, 40)}\"" for x in cands[:5]]
    card = head
    for prt in parts:
        if ntok(card + " " + prt) > budget:
            continue
        card += " " + prt
    return card


def pilot_card(ep, o, src, m, fields, cands, qs, probs, budget):
    head = f"[obs {o['id']} | {clip_src(src)} | {o['L']} tokens" + (f" | {fields}]" if fields else "]")
    ans = {q["qid"]: p for q, p in zip(qs, probs)} if probs is not None else {}
    n_aff = getattr(m, "N_AFF", None) or 10 ** 6
    items = []
    if "AFF" in ans:
        p = ans["AFF"]
        top = sorted(range(len(cands)), key=lambda i: -p[i])[:n_aff]
        items = [f"\"{_clip(cands[i], 40)}\" ({p[i]:.2f})" for i in top]
    elif getattr(m, "AFF_RANK", "reader") == "fixed":
        items = [_clip(c, 40) for c in cands[:n_aff]]
    yn = []
    for qid, _, lab in m.YN:
        if qid in ans:
            y = ans[qid][0]
            yn.append(f"{lab}: {'yes' if y >= 0.5 else 'no'} {max(y, 1 - y):.2f}")
    tail = (" " + " ".join(yn)) if yn else ""
    card = head
    for prt in items:
        if ntok(card + " " + prt + tail) > budget:
            continue
        card += " " + prt
    if ntok(card + tail) <= budget:
        card += tail
    else:
        for prt in yn:
            if ntok(card + " " + prt) <= budget:
                card += " " + prt
    return card


class ExtendedGate(Gate):
    def decide(self, o, rec, prev_action, t, prev_invalid, repaired):
        ep = self.ep
        if ep.env_name not in ("fever", "toolqa", "hotpotqa", "kgqa", "medagent", "sweloc"):
            return super().decide(o, rec, prev_action, t, prev_invalid, repaired)
        pm = None
        if ep.env_name in ("medagent",):
            from itr.benchmarks.registry import mod
            pm = mod(ep.env_name)
        info = {}
        src = o.get("source")
        if pm is not None and o["id"] == 0 and self.mode in ("never", "llm_read"):
            return "short", "full", dict(info, card_rule="first_obs")
        head_len = ntok(f"[obs {o['id']} | {clip_src(src)} | {o['L']} tokens | ]")
        if o["L"] < 2 * head_len:
            return "short", "full", dict(info, card_rule="2x_header")
        budget = int(min(250, 0.25 * o["L"]))
        if ep.cfg.get("card_variant") == "lexical":
            if pm is not None:
                p_fields, p_cands = pm.card_parts(ep, o)
                head = f"[obs {o['id']} | {clip_src(src)} | {o['L']} tokens" + (f" | {p_fields}]" if p_fields else "]")
                card = head
                for prt in [_clip(c, 40) for c in list(p_cands or [])[:getattr(pm, "N_AFF", None) or 10 ** 6]]:
                    if ntok(card + " " + prt) <= budget:
                        card += " " + prt
            else:
                card = lexical_card(ep, o, src, budget)
            o["card"] = card; o["card_len"] = ntok(card)
            info.update(card=card, card_len=o["card_len"], card_budget=budget, card_variant="lexical")
            if o["L"] < 2 * o["card_len"]:
                return "short", "full", dict(info, card_rule="2x_card")
            return self.rule_and_mode(o, {}, info)
        p_fields, p_cands = None, None
        if pm is not None:
            p_fields, p_cands = pm.card_parts(ep, o)
            p_cands = list(p_cands or [])
            aq = pm.aff_question(ep, o) if hasattr(pm, "aff_question") else pm.AFF_QUESTION
            qs = (([_choice("AFF", aq, p_cands)] if getattr(pm, "AFF_RANK", "reader") == "reader" and len(p_cands) >= 2 else [])
                  + [_yn(qid, text) for qid, text, _ in pm.YN])
        elif ep.env_name == "fever":
            title, heads, sents = fever_parts(ep, o)
            qs = ([_choice("SENT", Q_SENT, sents)] if len(sents) >= 2 else []) + [_yn("SUP", Q_SUP), _yn("REF", Q_REF), _yn("SUBJ", Q_SUBJ)]
        elif ep.env_name == "hotpotqa":
            title, heads, sents = fever_parts(ep, o)
            qs = ([_choice("SENT", Q_HSENT, sents)] if len(sents) >= 2 else []) + [_yn("ANS", Q_HANS), _yn("ENT", Q_HENT), _yn("SUBJ", Q_HSUBJ)]
        else:
            lines, meta, cands = toolqa_parts(ep, o)
            qs = ([_choice("LINE", Q_LINE, cands)] if len(cands) >= 2 else []) + [_yn("ANS", Q_ANS), _yn("ERR", Q_ERR)]
        try:
            with ep.timer("reader"):
                rtext = pm.reader_text(ep, o) if (pm is not None and hasattr(pm, "reader_text")) else o["text"]
                ans, meta = ep._reader().answer(f"Task: {ep.goal}\nObservation:\n{rtext}", qs)
            probs = [a["probs"] for a in ans]
            ep.tot["reader_tokens"] += meta.get("tokens", 0); ep.tot["reader_calls"] += 1
            info.update(reader_tokens=meta.get("tokens"), reader_latency=meta.get("latency"))
        except Exception as e:
            ep.tot["itr_reader_errors"] += 1
            ep.tot["itr_forced"]["reader_error"] = ep.tot["itr_forced"].get("reader_error", 0) + 1
            return "read", "full", dict(info, reader_error=f"{type(e).__name__}: {e}"[:300], forced="reader_error")
        card = pilot_card(ep, o, src, pm, p_fields, p_cands, qs, probs, budget) if pm is not None else build_card(ep, o, src, qs, probs, budget)
        o["card"] = card; o["card_len"] = ntok(card)
        if ep.cfg.get("card_variant") == "handle_only":
            info["card_full"] = card
            o["card"] = card = card.split("] ", 1)[0] + "]" if "] " in card else card
        f = {}
        for q, p in zip(qs, probs):
            if q["type"] == "yesno":
                f[f"{q['qid']}_p"], f[f"{q['qid']}_ent"], f[f"{q['qid']}_has"] = p[0], _ent(p), 1.0
            else:
                srt = sorted(p, reverse=True)
                f["top1_p"], f["top3_mass"], f["aff_ent"], f["n_aff"] = srt[0], sum(srt[:3]), _ent(p), float(len(p))
        for k in (tuple(q[0] for q in pm.YN) if pm is not None else ("SUP", "REF", "SUBJ", "ANS", "ERR") + (("ENT",) if ep.env_name == "hotpotqa" else ())):
            for s in ("_p", "_ent", "_has"):
                f.setdefault(k + s, 0.0)
        for k in ("top1_p", "top3_mass", "aff_ent", "n_aff"):
            f.setdefault(k, 0.0)
        confs = [max(p) for p in probs]
        f.update(conf_min=min(confs), conf_mean=sum(confs) / len(confs), logL=math.log(max(o["L"], 1)), step=float(t),
                 prev_invalid=float(bool(prev_invalid)), repaired=float(bool(repaired)),
                 since_read=float(t - getattr(ep, "last_read_t", -1)) if getattr(ep, "last_read_t", None) is not None else float(t),
                 card_ratio=o["card_len"] / max(o["L"], 1), G2_has=f.get("ERR_has", 0.0), G2_p=f.get("ERR_p", 0.0))
        if pm is not None:
            eq = getattr(pm, "ERR_QID", None)
            f.update(G2_has=f.get(f"{eq}_has", 0.0) if eq else 0.0, G2_p=f.get(f"{eq}_p", 0.0) if eq else 0.0)
        o["feats"] = f
        info.update(card=card, card_len=o["card_len"], card_budget=budget, questions=[dict(qid=q["qid"], text=q["text"], options=q["options"]) for q in qs],
                    answers=probs, features=f)
        if o["L"] < 2 * o["card_len"]:
            return "short", "full", dict(info, card_rule="2x_card")
        return self.rule_and_mode(o, f, info)
