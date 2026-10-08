import math, re
from itr.cards.base import header_of
from itr.common import ntok, content_words
import random
from itr.cards.questions import Q, generic_questions, declared_questions, ENV_TEMPLATES, CHECKABLE
from itr.common import stable_seed


def build_all_questions(env_name, ctx, state, asks=(), seed_parts=()):
    qs = generic_questions(ctx) + ENV_TEMPLATES[env_name](ctx, state) + declared_questions(list(asks))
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
    return out

CARD_QIDS = {
    "alfworld": ["G2", "G5", "G6", "A5", "G7", "A1"],
    "scienceworld": ["G2", "G1", "G4", "G5", "D", "S1"],
    "webshop": ["G2", "BP", "G1", "W7", "W3", "W4", "W6", "W5"],
}
FEATURE_QIDS = {b: [q for q in v] for b, v in CARD_QIDS.items()}
FEATURE_QIDS["webshop"] = ["G2", "BP", "G1", "W7", "W3", "W4", "W6", "W5", "W2"]
CARD_QIDS_WEB_FIX = ["G2", "BP", "W5", "W2", "W3", "W4", "G1", "W7", "W6"]
MAX_PER_QID = {"W5": 2}
PAGE_TYPES = ["init", "search", "item", "item_sub", "end", "other"]
MAX_ANSWERS, HANDLE_MAX, CARD_MAX = 6, 20, 60
ASIN_TITLE = re.compile(r"\[(B[0-9A-Z]{9})\]\s*\n\s*([^\n\[]+)")


def _fp(p):
    s = f"{p:.2f}"
    return s[1:] if s.startswith("0") else s


def _short(s, n):
    s = " ".join(str(s or "").split())
    return s if len(s) <= n else s[: n - 3] + "..."


def product_titles(text_obs):
    return {a: " ".join(t.split()[:8]) for a, t in ASIN_TITLE.findall(text_obs or "")}


def handle(o, source, header, max_tok=HANDLE_MAX):
    sw = (source or "start").split()
    hw = str(header).split()

    def mk(sw_, hw_, cut_s, cut_h):
        return f"[obs {o['id']} | {' '.join(sw_)}{'..' if cut_s else ''} | L={o['L']} | {' '.join(hw_)}{'..' if cut_h else ''}]"
    cs = ch = False
    h = mk(sw, hw, cs, ch)
    while ntok(h) > max_tok and len(sw) > 2:
        sw, cs = sw[:-1], True
        h = mk(sw, hw, cs, ch)
    while ntok(h) > max_tok and len(hw) > 2:
        hw, ch = hw[:-1], True
        h = mk(sw, hw, cs, ch)
    src_s, hdr_s = " ".join(sw), " ".join(hw)
    while ntok(h) > max_tok and len(src_s) > 6:
        src_s, cs = src_s[:-3], True
        h = mk([src_s], [hdr_s], cs, ch)
    while ntok(h) > max_tok and len(hdr_s) > 4:
        hdr_s, ch = hdr_s[:-3], True
        h = mk([src_s], [hdr_s], cs, ch)
    if ntok(h) > max_tok:
        h = f"[obs {o['id']} | L={o['L']}]"
    return h


def answer_text(q, p):
    j = max(range(len(p)), key=p.__getitem__)
    opt = q["options"][j]
    if q["qid"] == "BP":
        opt = opt.split(":")[0]
    lab = f"matching {q['label']}" if q["qid"] == "W5" else q["label"]
    return f"{lab}: {_short(opt, 32)} {_fp(p[j])}"


def render_typed_card(h, qs, probs, max_answers=MAX_ANSWERS, max_tok=CARD_MAX):
    parts = []
    for q, p in zip(qs, probs):
        cand = h + " " + " | ".join(parts + [answer_text(q, p)])
        if ntok(cand) > max_tok:
            continue
        parts.append(answer_text(q, p))
        if len(parts) >= max_answers:
            break
    return h + (" " + " | ".join(parts) if parts else "")


class Gate:
    def __init__(self, ep):
        self.ep = ep
        cfg = ep.cfg
        self.mode = ep.obs_mode
        self.theta = cfg.get("theta")
        self.tau = float(cfg.get("tau", 0.8))
        self.rand_rate = float(cfg.get("rand_rate", 0.3))
        self.len_thr = float(cfg.get("len_thr", float("inf")))
        self.short_thr = float(cfg.get("short_thr", 0.0))
        self.ctrl = None
        if self.mode == "gate":
            from itr.gate.model import load_controller
            self.ctrl = load_controller(cfg["controller"])
            if self.theta is None:
                self.theta = self.ctrl.meta["theta"]

    def questions(self, o, prev_action):
        ep = self.ep
        b = ep.env_name
        st = ep._state_for_questions()
        ctx = dict(goal=ep.goal, entities=ep.entities, prev_action=prev_action, admissible=ep.admissible, obs=o["text"])
        asks = getattr(ep, "last_asks", []) or []
        qs = build_all_questions(b, ctx, st, asks=asks, seed_parts=(b, ep.ep_id, ep.seed, o["id"]))
        fix = (b == "webshop" and ep.cfg.get("card_variant") == "web_fix")
        want = CARD_QIDS_WEB_FIX if fix else CARD_QIDS[b]
        if b == "webshop" and st.get("page_type") == "search":
            text_obs = getattr(ep.env, "last_text_obs", None) or o["text"]
            titles = product_titles(text_obs)
            asins = (st.get("asins") or [])[:10]
            if asins:
                opts = [f"{a}: {titles.get(a, '')}".strip().rstrip(":") for a in asins] + ["none"]
                bp = Q("BP", "choice", "Which listed product best matches the instruction?", opts, "best product")
                bp["canon_options"], bp["perm"], bp["checkable"] = list(opts), list(range(len(opts))), False
                qs.append(bp)
        by = {}
        for q in qs:
            by.setdefault(q["qid"], []).append(q)
        out = []
        for qid in want:
            for q in by.get(qid, [])[:(MAX_PER_QID.get(qid, 1) if fix else 1)]:
                out.append(q)
        return out[:(8 if fix else MAX_ANSWERS) + 2]

    def header(self, o):
        if self.ep.env_name == "webshop":
            return {"search": "search results", "item": "item page", "item_sub": "item detail", "init": "start page",
                    "end": "end"}.get(self.ep.env.state.get("page_type"), "page")
        return _short(header_of(o["text"], max_words=6), 36)

    def features(self, qs, probs, o, t, prev_invalid, repaired):
        ep = self.ep
        b = ep.env_name
        f = {}
        got = {}
        confs = []
        for q, p in zip(qs, probs):
            if q["qid"] in got:
                continue
            got[q["qid"]] = (q, p)
            confs.append(max(p))
        fq = A1_FEATURE_QIDS if (b == "webshop" and ep.cfg.get("card_variant") in ("a1", "a1lex")) else FEATURE_QIDS[b]
        for qid in fq:
            if qid in got:
                q, p = got[qid]
                v = p[q["options"].index("yes")] if q["type"] == "yesno" and "yes" in q["options"] else max(p)
                f[f"{qid}_p"] = v
                f[f"{qid}_ent"] = -sum(x * math.log(max(x, 1e-12)) for x in p)
                f[f"{qid}_has"] = 1.0
            else:
                f[f"{qid}_p"], f[f"{qid}_ent"], f[f"{qid}_has"] = 0.0, 0.0, 0.0
        f["conf_min"] = min(confs) if confs else 1.0
        f["conf_mean"] = sum(confs) / len(confs) if confs else 1.0
        f["logL"] = math.log(max(o["L"], 1))
        if b == "webshop":
            pt = ep.env.state.get("page_type") or "other"
            for x in PAGE_TYPES:
                f[f"page_{x}"] = float(pt == x)
        else:
            st = ep.env.action_type(o.get("source") or "") if o.get("source") else "start"
            f["src_go"] = float(st in ("go_to", "teleport_to"))
            f["src_look"] = float(st in ("look", "look_around", "look_at", "look_in", "examine", "inventory"))
            f["src_open"] = float(st in ("open", "close"))
            f["src_manip"] = float(st not in ("go_to", "teleport_to", "look", "look_around", "look_at", "look_in", "examine", "inventory", "open", "close", "start"))
            f["src_start"] = float(st == "start")
        f["since_read"] = float(t - ep.last_read_t)
        f["prev_invalid"] = float(bool(prev_invalid))
        f["repaired"] = float(bool(repaired))
        return f

    def decide(self, o, rec, prev_action, t, prev_invalid, repaired):
        ep = self.ep
        if ep.env_name == "webshop" and ep.cfg.get("card_variant") in ("a1", "a1lex"):
            return a1_decide(self, o, rec, prev_action, t, prev_invalid, repaired)
        info = {}
        try:
            qs = self.questions(o, prev_action)
            with ep.timer("reader"):
                ans, meta = ep.rt.readers[ep.cfg["reader"]].answer(ep._reader_state(prev_action, o["text"]), qs)
            probs = [a["probs"] for a in ans]
            ep.tot["reader_tokens"] += meta.get("tokens", 0); ep.tot["reader_calls"] += 1
            info.update(reader_tokens=meta.get("tokens"), reader_latency=meta.get("latency"))
        except Exception as e:
            ep.tot["itr_reader_errors"] += 1
            ep.tot["itr_forced"]["reader_error"] = ep.tot["itr_forced"].get("reader_error", 0) + 1
            info.update(reader_error=f"{type(e).__name__}: {e}"[:300])
            return "read", "full", dict(info, forced="reader_error")
        h = handle(o, o.get("source"), self.header(o))
        if ep.cfg.get("card_variant") == "web_fix" and ep.env_name == "webshop":
            card = render_typed_card(h, qs, probs, max_answers=8, max_tok=80)
        else:
            card = render_typed_card(h, qs, probs)
        o["card"] = card; o["card_len"] = ntok(card)
        f = self.features(qs, probs, o, t, prev_invalid, repaired)
        o["feats"] = f
        info.update(card=card, card_len=o["card_len"], questions=[dict(qid=q["qid"], text=q["text"], options=q["options"]) for q in qs],
                    answers=probs, features=f)
        return self.rule_and_mode(o, f, info)

    def rule_and_mode(self, o, f, info):
        ep = self.ep
        g2 = f.get("G2_p", 0.0) if f.get("G2_has") else 0.0
        forced = None
        prev_invalid, repaired = bool(f.get("prev_invalid")), bool(f.get("repaired"))
        if self.mode in ("gate", "thresh", "rand", "length", "short"):
            if o["id"] == 0:
                forced = "first_obs"
            elif prev_invalid and not repaired:
                forced = "after_invalid"
            elif g2 > 0.5:
                forced = "p_error"
        if forced:
            ep.tot["itr_forced"][forced] = ep.tot["itr_forced"].get(forced, 0) + 1
            return "read", "full", dict(info, forced=forced)
        if self.mode == "gate" and ep.cfg.get("dtv"):
            return "pending", "card", dict(info, dtv_pending=True)
        if self.mode == "gate":
            with ep.timer("controller"):
                p = self.ctrl.predict_one(f)
            info.update(p_hat=p, theta=self.theta)
            dec = "read" if p >= self.theta else "skip"
        elif self.mode == "thresh":
            info.update(score=f["conf_min"], tau=self.tau)
            dec = "read" if f["conf_min"] < self.tau else "skip"
        elif self.mode == "rand":
            u = ep.rng.random()
            info.update(u=u, rate=self.rand_rate)
            dec = "read" if u < self.rand_rate else "skip"
        elif self.mode == "length":
            info.update(len_thr=self.len_thr)
            dec = "read" if o["L"] > self.len_thr else "skip"
        elif self.mode == "short":
            info.update(short_thr=self.short_thr)
            dec = "read" if o["L"] < self.short_thr else "skip"
        else:
            dec = "skip"
        return dec, ("full" if dec == "read" else "card"), info


A1_BUTTONS = ["Back to Search", "< Prev", "Next >", "Description", "Features", "Reviews", "Attributes", "Buy Now"]
A1_EXTRA = ["G1", "W7", "W3", "W4", "W6"]
A1_FEATURE_QIDS = ["G2", "BP", "W5", "SA", "G1", "W7", "W3", "W4", "W6"]
_ASIN_LINE = re.compile(r"^\[(B[0-9A-Z]{9})\]$")


def parse_products(text_obs):
    lines = [l.strip() for l in (text_obs or "").split("\n")]
    out = {}
    for i, l in enumerate(lines):
        m = _ASIN_LINE.match(l)
        if m:
            title = lines[i + 1] if i + 1 < len(lines) else ""
            price = lines[i + 2] if i + 2 < len(lines) and lines[i + 2].startswith("$") else ""
            out[m.group(1)] = (" ".join(title.split()[:6]), price)
    return out


def a1_affordances(state, text_obs):
    clk = set(state.get("clickables") or [])
    page = state.get("page_type")
    buttons = [b for b in A1_BUTTONS if b in clk]
    prods = parse_products(text_obs)
    products = [(a, *prods.get(a, ("", ""))) for a in (state.get("asins") or [])[:10] if a in clk] if page == "search" else []
    groups = {}
    if page in ("item", "item_sub"):
        for v, t in (state.get("option_types") or {}).items():
            if v in clk:
                groups.setdefault(t, []).append(v)
    return dict(buttons=buttons, products=products, options=groups)


def a1_questions(ep, o, prev_action, page):
    st = ep._state_for_questions()
    ctx = dict(goal=ep.goal, entities=ep.entities, prev_action=prev_action, admissible=ep.admissible, obs=o["text"])
    base = build_all_questions("webshop", ctx, st, asks=[], seed_parts=("webshop", ep.ep_id, ep.seed, o["id"]))
    by = {}
    for q in base:
        by.setdefault(q["qid"], []).append(q)
    qs = list(by.get("G2", [])[:1])
    text_obs = getattr(ep.env, "last_text_obs", None) or o["text"]
    if page == "search":
        titles = product_titles(text_obs)
        asins = (st.get("asins") or [])[:10]
        if asins:
            opts = [f"{a}: {titles.get(a, '')}".strip().rstrip(":") for a in asins] + ["none"]
            bp = Q("BP", "choice", "Which listed product best matches the instruction?", opts, "best product")
            bp["canon_options"], bp["perm"], bp["checkable"] = list(opts), list(range(len(opts))), False
            qs.append(bp)
    if page in ("item", "item_sub"):
        groups = {}
        for v, t in (st.get("option_types") or {}).items():
            groups.setdefault(t, []).append(v)
        for t, vals in groups.items():
            if len(vals) >= 2:
                q = Q("W5", "choice", f"Which {t} matches the instruction?", vals[:12], t, key=t)
                q["canon_options"], q["perm"], q["checkable"] = list(vals[:12]), list(range(len(vals[:12]))), False
                qs.append(q)
        sa = Q("SA", "yesno", "Does this product satisfy every attribute in the instruction?", ["yes", "no"], "satisfies all attributes")
        sa["canon_options"], sa["perm"], sa["checkable"] = ["yes", "no"], [0, 1], False
        qs.append(sa)
    for qid in A1_EXTRA:
        qs += by.get(qid, [])[:1]
    return qs


def a1_card(o, page_label, aff, qs, probs, budget, visit_clicks=None):
    head = f"[obs {o['id']} | L={o['L']} | {page_label}]"
    by = {}
    for q, p in zip(qs, probs):
        by.setdefault(q["qid"], []).append(answer_text(q, p))
    parts = []
    items = []
    for t, vals in aff["options"].items():
        items.append(f"{t}: " + ", ".join(vals))
    for a, title, price in aff["products"]:
        items.append(f"{a} {title}{(' ' + price) if price else ''}".strip())
    if visit_clicks is not None:
        line = option_line(qs, probs, aff, visit_clicks)
        if line:
            items.insert(0, line)
        order = ("SA", "BP", "G2")
    else:
        order = ("W5", "SA", "BP", "G2")
    for qid in order:
        items += by.get(qid, [])
    if aff["buttons"]:
        items.append("buttons: " + " ".join(f"[{b}]" for b in aff["buttons"]))
    for qid in A1_EXTRA:
        items += by.get(qid, [])
    card = head
    for it in items:
        cand = card + (" " if not parts else " | ") + it
        if ntok(cand) > budget:
            continue
        parts.append(it)
        card = cand
    return card


def item_visit_clicks(actions):
    vals = []
    for a in reversed(actions or []):
        a = (a or "").strip()
        m = re.match(r"^click\[(.+)\]$", a)
        if a.startswith("search[") or (m and (m.group(1) == "Back to Search" or re.fullmatch(r"B[0-9A-Z]{9}", m.group(1)))):
            break
        if m and m.group(1) not in A1_BUTTONS:
            vals.append(m.group(1))
    return vals


def option_line(qs, probs, aff, visit_clicks):
    clicked = {v.lower() for v in visit_clicks}
    todo, done = [], []
    for q, p in zip(qs, probs):
        if q["qid"] != "W5":
            continue
        t = q["label"]
        vals = aff["options"].get(t) or q["options"]
        hit = [v for v in vals if v.lower() in clicked]
        if hit:
            done.append(f"{t} -> {hit[-1]}")
        else:
            j = max(range(len(p)), key=p.__getitem__)
            todo.append(f"{t} -> click[{q['options'][j]}] ({_fp(p[j])})")
    if todo:
        return "options still to select: " + "; ".join(todo)
    if done:
        return "options selected: " + "; ".join(done)
    return None


def a1_decide(gate, o, rec, prev_action, t, prev_invalid, repaired):
    ep = gate.ep
    info = {}
    page = ep.env.state.get("page_type") or "page"
    label = gate.header(o)
    head = f"[obs {o['id']} | L={o['L']} | {label}]"
    if o["L"] < 2 * ntok(head):
        return "short", "full", dict(info, card_rule="2x_header")
    budget = int(min(200, 0.25 * o["L"]))
    if ep.cfg.get("card_variant") == "a1lex":
        return a1lex_decide(gate, o, page, label, budget, t, prev_invalid, repaired)
    try:
        qs = a1_questions(ep, o, prev_action, page)
        with ep.timer("reader"):
            ans, meta = ep.rt.readers[ep.cfg["reader"]].answer(ep._reader_state(prev_action, o["text"]), qs)
        probs = [a["probs"] for a in ans]
        ep.tot["reader_tokens"] += meta.get("tokens", 0); ep.tot["reader_calls"] += 1
        info.update(reader_tokens=meta.get("tokens"), reader_latency=meta.get("latency"))
    except Exception as e:
        ep.tot["itr_reader_errors"] += 1
        ep.tot["itr_forced"]["reader_error"] = ep.tot["itr_forced"].get("reader_error", 0) + 1
        return "read", "full", dict(info, reader_error=f"{type(e).__name__}: {e}"[:300], forced="reader_error")
    aff = a1_affordances(ep.env.state, getattr(ep.env, "last_text_obs", None) or o["text"])
    vc = item_visit_clicks(getattr(ep, "recent_actions", [])) if (ep.cfg.get("option_line") and page in ("item", "item_sub")) else None
    card = a1_card(o, label, aff, qs, probs, budget, visit_clicks=vc)
    o["card"] = card; o["card_len"] = ntok(card)
    f = gate.features(qs, probs, o, t, prev_invalid, repaired)
    w5 = [max(p) for q, p in zip(qs, probs) if q["qid"] == "W5"]
    f.update(W5_min=min(w5) if w5 else 1.0, n_options=float(sum(len(v) for v in aff["options"].values())), n_products=float(len(aff["products"])),
             card_ratio=o["card_len"] / max(o["L"], 1))
    o["feats"] = f
    info.update(card=card, card_len=o["card_len"], card_budget=budget, questions=[dict(qid=q["qid"], text=q["text"], options=q["options"]) for q in qs],
                answers=probs, features=f)
    if o["L"] < 2 * o["card_len"]:
        return "short", "full", dict(info, card_rule="2x_card")
    return gate.rule_and_mode(o, f, info)


def lex_option_line(type_groups, aff, visit_clicks):
    clicked = {v.lower() for v in visit_clicks}
    todo, done = [], []
    for t, vals0 in type_groups.items():
        vals = aff["options"].get(t) or vals0
        hit = [v for v in vals if v.lower() in clicked]
        if hit:
            done.append(f"{t} -> {hit[-1]}")
        else:
            todo.append(t)
    if todo:
        return "options still to select: " + ", ".join(todo)
    if done:
        return "options selected: " + "; ".join(done)
    return None


def a1lex_card(o, page_label, aff, budget, line=None):
    head = f"[obs {o['id']} | L={o['L']} | {page_label}]"
    items = []
    if line:
        items.append(line)
    for t, vals in aff["options"].items():
        items.append(f"{t}: " + ", ".join(vals))
    for a, title, price in aff["products"]:
        items.append(f"{a} {title}{(' ' + price) if price else ''}".strip())
    if aff["buttons"]:
        items.append("buttons: " + " ".join(f"[{b}]" for b in aff["buttons"]))
    card, parts = head, []
    for it in items:
        cand = card + (" " if not parts else " | ") + it
        if ntok(cand) > budget:
            continue
        parts.append(it)
        card = cand
    return card


def a1lex_decide(gate, o, page, label, budget, t, prev_invalid, repaired):
    ep = gate.ep
    aff = a1_affordances(ep.env.state, getattr(ep.env, "last_text_obs", None) or o["text"])
    line = None
    if ep.cfg.get("option_line") and page in ("item", "item_sub"):
        groups = {}
        for v, ty in (ep._state_for_questions().get("option_types") or {}).items():
            groups.setdefault(ty, []).append(v)
        groups = {ty: vals for ty, vals in groups.items() if len(vals) >= 2}
        line = lex_option_line(groups, aff, item_visit_clicks(getattr(ep, "recent_actions", [])))
    card = a1lex_card(o, label, aff, budget, line)
    o["card"] = card; o["card_len"] = ntok(card)
    f = gate.features([], [], o, t, prev_invalid, repaired)
    f.update(W5_min=1.0, n_options=float(sum(len(v) for v in aff["options"].values())), n_products=float(len(aff["products"])),
             card_ratio=o["card_len"] / max(o["L"], 1))
    o["feats"] = f
    info = dict(card=card, card_len=o["card_len"], card_budget=budget, card_variant="a1lex", features=f)
    if o["L"] < 2 * o["card_len"]:
        return "short", "full", dict(info, card_rule="2x_card")
    return gate.rule_and_mode(o, f, info)
