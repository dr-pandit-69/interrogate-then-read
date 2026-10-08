import math, random, re, time
from itr.agent import parse_reply, action_logprob
from itr.common import content_words
from itr.canonical import canon
from itr.common import ntok, Timer
from itr.episodes.base import Episode, READ_RE, READ_CAP, obs_hash
from itr.prompts import base as P
from itr.repair import ladder as RP
from itr.repair import diagnose as DC
VETO_Q = "Given this observation, is '{cmd}' a sensible next step for the task?"

LIST_MARKER = "[command list shown]"
STALL_TEXT = "You seem to be repeating yourself. Commands available here that you have not used in the last 6 steps (most relevant first): "
STALL_QUESTION = "Which command best advances the task from here?"


def action_conf(text, lp_content, action):
    if not lp_content or not action:
        return None, None, None
    toks = [c.get("token", "") for c in lp_content]
    lps = [c.get("logprob", 0.0) for c in lp_content]
    full = "".join(toks)
    i = full.rfind(action)
    if i < 0:
        return None, None, None
    j = i + len(action)
    pos, sel = 0, []
    for tk, lp in zip(toks, lps):
        a, b = pos, pos + len(tk)
        if b > i and a < j:
            sel.append(lp)
        pos = b
    if not sel:
        return None, None, None
    return sum(sel) / len(sel), min(sel), math.exp(sel[0])
ITR_COUNTERS = ("itr_invalid_proposed", "itr_rep_R1", "itr_rep_fuzzy", "itr_rep_R2", "itr_rep_R3", "itr_rep_R4", "itr_rep_none",
               "itr_repair_reader_calls", "itr_repair_reader_tokens", "itr_repair_reader_errors", "itr_menu_events", "itr_menu_reader_calls",
               "itr_menu_reader_tokens", "itr_menu_nonzero", "itr_gated_obs", "itr_short_obs", "itr_card_obs", "itr_read_obs",
               "itr_reader_errors", "itr_list_tokens", "itr_msg_tokens", "itr_paired", "itr_paired_div", "itr_exec_invalid",
               "itr_stall_events", "itr_stall_hints", "itr_stall_reader_calls", "itr_stall_reader_tokens", "itr_stall_tokens",
               "itr_dtv_card_calls", "itr_dtv_reads",
               "itr_rep_DC", "itr_dc_diag_calls", "itr_dc_diag_tokens", "itr_dc_diag_errors", "itr_dc_prereq", "itr_dc_completed", "itr_dc_notes",
               "itr_dc_oracle", "itr_veto_calls", "itr_veto_errors",
               "itr_dc_target_checks", "itr_dc_target_notes", "itr_dc_target_errors")


def episode_class_cards(name):
    if name == "cards":
        return CardEpisode
    raise KeyError(name)


class CardEpisode(Episode):
    def __init__(self, env, env_name, ep_id, cfg, rt, seed):
        super().__init__(env, env_name, ep_id, cfg, rt, seed)
        self.repair_mode = cfg.get("repair")
        self.fuzzy_thr = float(cfg.get("fuzzy_thr", 85.0))
        self.tau_r = float(cfg.get("tau_r", 0.5))
        self.tau_d = float(cfg.get("tau_d", 0.7))
        self.holding = None
        self.s1_menu = bool(cfg.get("s1_menu", self.repair_mode == "s1"))
        self.list_mode = bool(cfg.get("list_mode", False))
        self.obs_mode = cfg.get("obs_mode", "full")
        self.L0 = int(cfg.get("L0", 48))
        self.paired = bool(cfg.get("paired", False))
        self.fail_streak = 0
        self.last_read_t = 0
        self.gate = None
        if self.obs_mode in ("gate", "never", "thresh", "rand", "llm_read", "length", "short") or self.paired:
            from itr.cards.typed import Gate
            self.gate = Gate(self)
        for k in ITR_COUNTERS:
            self.tot[k] = 0
        self.tot["itr_forced"] = {}

    def _render(self, o, view):
        if view == "list":
            body = o["text"]
            if o.get("adm_list") and o["id"] == len(self.obs) - 1:
                body = body + "\n" + RP.list_message(o["adm_list"], header="Available commands")
        else:
            body = super()._render(o, view)
        if view in ("masked", "dropped"):
            return body
        if o.get("prefix"):
            body = o["prefix"] + " " + body
        if o.get("annex"):
            body = body + "\n" + (o["annex"] if o["id"] == len(self.obs) - 1 else LIST_MARKER)
        return body

    def _observe(self, text, source, prev_action, asks, t, prev_invalid=False, repaired=False, prefix=None, annex=None):
        oid = len(self.obs)
        o = dict(id=oid, text=text, source=source, L=ntok(text), hash=obs_hash(text), prefix=prefix, annex=annex)
        self.obs.append(o)
        rec = dict(obs_id=oid, L=o["L"], source_action=source, obs_hash=o["hash"], obs_text=text, prev_invalid=bool(prev_invalid),
                   repaired=bool(repaired))
        if prefix:
            rec["repair_prefix"] = prefix
        if annex:
            rec["repair_annex"] = annex
        if self.list_mode:
            o["adm_list"] = list(self.admissible)
            self.view[oid] = "list"
            rec["view"] = "list"
            self.tot["itr_list_tokens"] += ntok(RP.list_message(o["adm_list"], header="Available commands"))
            return rec
        mode = self.obs_mode
        if mode in ("full", "mask") and not self.paired:
            self.view[oid] = "full"; rec["view"] = "full"
            return rec
        a1 = (self.env_name == "webshop" and self.cfg.get("card_variant") in ("a1", "a1lex")) or self.env_name in ("fever", "toolqa", "hotpotqa", "kgqa", "medagent", "sweloc")
        if not a1 and o["L"] <= self.L0:
            self.view[oid] = "full"; rec.update(view="full", decision="short")
            self.tot["itr_short_obs"] += 1
            return rec
        if mode == "summ":
            k = self.cfg["summ_k"]
            try:
                with self.timer("summarizer"):
                    s, r = self.rt.summarizer.summarize((P.SUMMARIZER_PROMPT_REVIEW if self.cfg.get("summ_prompt") == "review" else P.SUMMARIZER_PROMPT).format(goal=self.goal, a=prev_action or "none", o=text, k=k), k)
            except Exception as e:
                self.tot["itr_forced"]["summarizer_error"] = self.tot["itr_forced"].get("summarizer_error", 0) + 1
                self.view[oid] = "full"
                rec.update(view="full", decision="read", forced="summarizer_error", summarizer_error=f"{type(e).__name__}: {e}"[:300])
                return rec
            o["summary"] = s or "(empty summary)"; self.view[oid] = "summary"
            self.tot["summarizer_prompt_tokens"] += r["prompt_tokens"]; self.tot["summarizer_decode_tokens"] += r["completion_tokens"]
            self.tot["summarizer_calls"] += 1
            rec.update(view="summary", summary=o["summary"], summ_tokens=r["completion_tokens"])
            return rec
        dec, view, info = self.gate.decide(o, rec, prev_action, t, prev_invalid, repaired)
        if self.paired:
            view = "full"
        self.view[oid] = view
        rec.update(view=view, decision=dec, **info)
        if dec == "short":
            self.tot["itr_short_obs"] += 1
            return rec
        self.tot["itr_gated_obs"] += 1
        if dec == "pending":
            return rec
        if view == "card":
            self.tot["itr_card_obs"] += 1
        else:
            self.tot["itr_read_obs"] += 1
            self.last_read_t = t
            o["read_by_gate"] = True
        return rec

    def _agent(self, history, override=None, role="main", aux=False):
        msgs, ov, dropped, r = self._chat_fit(history, override)
        if dropped:
            self.tot["truncations"] += 1
        self._account(r, aux=aux)
        th, act, asks, leak, pf = parse_reply(r["text"])
        forced = False
        lp_content, raw_text = r.get("logprobs"), r["text"]
        if pf and r.get("finish") == "length":
            partial = re.sub(r"<think>.*?</think>", "", r["text"], flags=re.S).rstrip()
            cm = msgs + [{"role": "assistant", "content": partial + "\nAction:"}]
            with self.timer("agent"):
                r2 = self.rt.agent.chat(cm, max_tokens=48, stop=["\n"], logprobs=False,
                                        extra={"continue_final_message": True, "add_generation_prompt": False})
            self._account(r2, aux=aux)
            if not aux:
                self.tot["forced_action_completions"] = self.tot.get("forced_action_completions", 0) + 1
            r = dict(r, text=partial + "\nAction: " + r2["text"].strip())
            th, act, asks, leak, pf2 = parse_reply(r["text"])
            forced = True
            lp_content = None
        self.tot["parse_failures"] += int(pf) if not aux else 0
        self.tot["think_leaks"] += int(leak) if not aux else 0
        slp, mlp = action_logprob(raw_text, lp_content, act)
        cmean, cmin, pfirst = action_conf(raw_text, lp_content, act)
        clean = re.sub(r"<think>.*?</think>", "", r["text"], flags=re.S).strip()
        return dict(role=role, text=clean, thought=th, action=act, asks=asks, think_leak=leak, parse_fail=pf, forced_action=forced,
                    action_lp_sum=slp, action_lp_mean=mlp, action_lp_min=cmin, action_p_first=pfirst, prompt_tokens=r["prompt_tokens"],
                    cached_tokens=r["cached_tokens"], completion_tokens=r["completion_tokens"], latency=r["latency"], ttft=r.get("ttft"),
                    dropped=dropped, finish=r.get("finish"))

    def _decide(self, cur, t):
        oid = cur.get("obs_id")
        if self.obs_mode == "mask":
            w = self.cfg["mask_w"]
            ov = {i: ("masked" if (oid - i) >= w else "full") for i in range(len(self.obs))}
            r = self._agent(self.history, ov)
            return r, r["action"], [r]
        if cur.get("dtv_pending") and not cur.get("dtv_done"):
            return self._decide_dtv(cur, t, oid)
        ov = None
        w = self.cfg.get("mask_read_w")
        if w:
            ov = {j: "card" for j in range(len(self.obs))
                  if j <= oid - w and self.obs[j].get("read_by_gate") and self.obs[j].get("card")}
        r = self._agent(self.history, ov)
        calls = [r]
        if self.paired and cur.get("card") and cur.get("decision") not in ("short", None):
            rS = self._agent(self.history, {oid: "card"}, role="S", aux=True)
            calls.append(rS)
            cR = canon(self.env_name, r["action"], self.admissible)
            cS = canon(self.env_name, rS["action"], self.admissible)
            page = self.env.state.get("page_type") if self.env_name == "webshop" else None
            adm_c = RP.adm_canon_set(self.env_name, self.admissible, page)
            tR, tS = self.env.action_type(r["action"] or ""), self.env.action_type(rS["action"] or "")
            vS = RP.is_admissible(self.env_name, rS["action"], adm_c, page)
            harm = int(cR != cS and (not vS or RP.is_terminal(self.env_name, rS["action"]) or
                                     (self.env_name == "webshop" and (tR in ("click_item", "click_option") or tS in ("click_item", "click_option")))))
            cur.update(a_R=r["action"], a_S=rS["action"], canon_R=cR, canon_S=cS, label=int(cR != cS), valid_R=RP.is_admissible(self.env_name, r["action"], adm_c, page),
                       valid_S=vS, terminal_S=RP.is_terminal(self.env_name, rS["action"]), type_R=tR, type_S=tS, harmful=harm, page_type=page,
                       S_lp_mean=rS.get("action_lp_mean"), S_lp_min=rS.get("action_lp_min"), S_p_first=rS.get("action_p_first"),
                       R_lp_mean=r.get("action_lp_mean"), R_lp_min=r.get("action_lp_min"), R_p_first=r.get("action_p_first"))
            self.tot["itr_paired"] += 1; self.tot["itr_paired_div"] += int(cR != cS)
        return r, r["action"], calls

    def _mask_override(self, oid):
        w = self.cfg.get("mask_read_w")
        if not w:
            return None
        return {j: "card" for j in range(len(self.obs)) if j <= oid - w and self.obs[j].get("read_by_gate") and self.obs[j].get("card")}

    def _decide_dtv(self, cur, t, oid):
        cur["dtv_done"] = True
        o = self.obs[oid]
        rS = self._agent(self.history, self._mask_override(oid), role="card_view")
        self.tot["itr_dtv_card_calls"] += 1
        f = dict(o.get("feats") or {})
        f.update(S_lp_mean=rS.get("action_lp_mean") if rS.get("action_lp_mean") is not None else 0.0,
                 S_lp_min=rS.get("action_lp_min") if rS.get("action_lp_min") is not None else 0.0,
                 S_p_first=rS.get("action_p_first") if rS.get("action_p_first") is not None else 0.0,
                 S_conf_missing=float(rS.get("action_lp_mean") is None))
        if self.cfg.get("veto"):
            try:
                with self.timer("reader"):
                    ans, meta = self._reader().answer(f"Task: {self.goal}\nCurrent observation:\n{o['text']}",
                                                      [dict(qid="VETO", id="VETO", type="choice", text=VETO_Q.format(cmd=rS["action"]),
                                                            options=["yes", "no"], label="veto")])
                f["veto"] = 1.0 - float(ans[0]["probs"][0])
                self.tot["itr_veto_calls"] += 1; self.tot["reader_calls"] += 1; self.tot["reader_tokens"] += meta.get("tokens", 0)
            except Exception as e:
                f["veto"] = 1.0
                self.tot["itr_veto_errors"] += 1
                cur["veto_error"] = f"{type(e).__name__}: {e}"[:200]
            cur["veto"] = f["veto"]
        with self.timer("controller"):
            p = self.gate.ctrl.predict_one(f)
        cur.update(p_hat=p, theta=self.gate.theta, dtv_card_action=rS["action"], dtv_features_conf=dict(S_lp_mean=f["S_lp_mean"], S_lp_min=f["S_lp_min"], S_p_first=f["S_p_first"]))
        if p >= self.gate.theta:
            self.view[oid] = "full"; o["read_by_gate"] = True; self.last_read_t = t
            self.tot["itr_read_obs"] += 1; self.tot["itr_dtv_reads"] += 1
            cur.update(view="full", decision="read")
            r = self._agent(self.history, self._mask_override(oid))
            return r, r["action"], [rS, r]
        self.tot["itr_card_obs"] += 1
        cur.update(view="card", decision="skip")
        return rS, rS["action"], [rS]

    def _stall_check(self, t):
        tr = self.trace
        n = len(tr)
        if n < 5 or t - self.last_hint_t < 5:
            return False
        rep = sum(1 for i in range(max(0, n - 4), n) if tr[i] in tr[max(0, i - 6):i])
        return rep >= 2

    def _stall_hint(self, obs_text, thought):
        used = {a for a, _ in self.trace[-6:]}
        cands = []
        for a in dict.fromkeys(self.admissible):
            if self.env_name == "webshop" and a.startswith("search["):
                continue
            c = canon(self.env_name, a, self.admissible)
            if c in used:
                continue
            cands.append(a)
        if len(cands) < 2:
            return None
        gw, ow, tw = set(content_words(self.goal)), set(content_words(obs_text)), set(content_words(thought or ""))
        cands.sort(key=lambda a: (-(2 * len(set(content_words(a)) & gw) + len(set(content_words(a)) & ow) + len(set(content_words(a)) & tw)), len(a)))
        sl = cands[:12]
        probs, err = None, None
        q = dict(qid="STALL", id="STALL", type="choice", text=STALL_QUESTION, options=list(sl), label="advance")
        recent = "; ".join(x for x in self.recent_actions[-6:])
        state = f"Task: {self.goal}\nRecent actions: {recent}\nCurrent observation:\n{obs_text}"
        try:
            with self.timer("reader"):
                ans, meta = self._reader().answer(state, [q])
            probs = ans[0]["probs"]
            self.tot["itr_stall_reader_calls"] += 1; self.tot["itr_stall_reader_tokens"] += meta.get("tokens", 0)
            self.tot["reader_calls"] += 1; self.tot["reader_tokens"] += meta.get("tokens", 0)
            order = [sl[i] for i in sorted(range(len(sl)), key=lambda i: -probs[i])]
        except Exception as e:
            err = f"{type(e).__name__}: {e}"[:200]
            order = list(sl)
        shown = order[:8]
        return dict(text=STALL_TEXT + "; ".join(shown), shortlist=sl, probs=probs, shown=shown, reader_error=err)

    def _reader(self):
        return self.rt.readers[self.cfg["reader"]]

    def _repair(self, act, reply, cur):
        if not self.repair_mode or READ_RE.match(act or ""):
            return act, None
        page = self.env.state.get("page_type") if self.env_name == "webshop" else None
        adm = list(self.admissible)
        adm_c = RP.adm_canon_set(self.env_name, adm, page)
        if RP.is_admissible(self.env_name, act, adm_c, page):
            return act, None
        self.tot["itr_invalid_proposed"] += 1
        thought = (reply or {}).get("thought", "")
        rep = dict(proposed=act, page=page, n_admissible=len(adm), fail_streak=self.fail_streak)
        x = RP.r1(self.env_name, act, adm)
        if x:
            self.tot["itr_rep_R1"] += 1
            rep.update(rung="R1", executed=x)
            return x, rep
        if self.repair_mode in ("dc", "dc_oracle"):
            self.tot["itr_rep_DC"] += 1
            rep.update(rung="DC", executed=act)
            return act, rep
        if self.repair_mode == "fuzzy":
            x, s = RP.fuzzy(self.env_name, act, adm, self.env.action_type, self.fuzzy_thr)
            rep["fuzzy_score"] = s
            if x:
                self.tot["itr_rep_fuzzy"] += 1
                rep.update(rung="fuzzy", executed=x)
                return x, rep
            self.tot["itr_rep_none"] += 1
            rep.update(rung="none", executed=act)
            return act, rep
        sl = RP.shortlist(self.env_name, act, thought, adm, 8, page)
        probs, err = None, None
        if sl:
            q = RP.r2_question(sl)
            try:
                with self.timer("reader"):
                    ans, meta = self._reader().answer(RP.r2_state(self.goal, thought, act, cur.get("obs_text") or ""), [q])
                probs = ans[0]["probs"]
                self.tot["itr_repair_reader_calls"] += 1; self.tot["itr_repair_reader_tokens"] += meta.get("tokens", 0)
                self.tot["reader_calls"] += 1; self.tot["reader_tokens"] += meta.get("tokens", 0)
            except Exception as e:
                err = f"{type(e).__name__}: {e}"
                self.tot["itr_repair_reader_errors"] += 1
        opts = sl + [RP.NONE_OPTION]
        rep.update(shortlist=sl, probs=probs, reader_error=err)
        if probs:
            j = max(range(len(probs)), key=probs.__getitem__)
            rep.update(top=opts[j], p_top=probs[j])
            if opts[j] != RP.NONE_OPTION and probs[j] >= self.tau_r and not RP.is_terminal(self.env_name, opts[j]):
                self.tot["itr_rep_R2"] += 1
                rep.update(rung="R2", executed=opts[j])
                return opts[j], rep
            order = [opts[i] for i in sorted(range(len(sl)), key=lambda i: -probs[i])]
        else:
            order = list(sl)
        if self.fail_streak >= 1:
            k = 40 if self.env_name == "scienceworld" else 10 ** 6
            full = RP.shortlist(self.env_name, act, thought, adm, k, page) if self.env_name == "scienceworld" else \
                [a for a in dict.fromkeys(adm) if not (self.env_name == "webshop" and a.startswith("search[") and page != "init")]
            if self.env_name == "scienceworld":
                full = list(dict.fromkeys(order + full))[:40]
            self.tot["itr_rep_R4"] += 1
            rep.update(rung="R4", executed=act, list=full)
        else:
            self.tot["itr_rep_R3"] += 1
            rep.update(rung="R3", executed=act, list=order[:8])
        return act, rep

    def _dc_diagnose(self, act, thought, obs):
        rel = DC.related(act, self.admissible)
        try:
            with self.timer("reader"):
                ans, meta = self._reader().answer(DC.diag_state(self.goal, thought, act, obs, rel, self.holding, self.env_name), [DC.diag_question(act)])
            p = ans[0]["probs"]
            self.tot["itr_dc_diag_calls"] += 1; self.tot["itr_dc_diag_tokens"] += meta.get("tokens", 0)
            self.tot["reader_calls"] += 1; self.tot["reader_tokens"] += meta.get("tokens", 0)
            lab, pl, q = DC.pick(self.env_name, act, p, self.holding)
            return dict(label=lab, p=float(pl), probs=p, probs_masked=q, related=rel)
        except Exception as e:
            self.tot["itr_dc_diag_errors"] += 1
            return dict(label=None, p=0.0, probs=None, related=rel, error=f"{type(e).__name__}: {e}"[:200])

    def _dc_step(self, cmd):
        with self.timer("env"):
            sr = self.env.step(cmd)
        if self.env_name == "alfworld":
            mm = re.match(r"^(?:go to|open) ([a-z]+ \d+)", (cmd or "").lower())
            if mm:
                self.qstate["visited"].add(mm.group(1))
        return sr

    def _dc_execute(self, act, reply, cur, rep, budget):
        thought = (reply or {}).get("thought", "")
        obs = cur.get("obs_text") or ""
        page = self.env.state.get("page_type") if self.env_name == "webshop" else None
        pre_done, diags, last_sr = [], [], None
        for _ in range(2):
            if len(pre_done) + 1 >= max(budget, 1):
                break
            olab, oplace = DC.oracle_full(self.env_name, act, self.admissible, self.holding) if self.repair_mode == "dc_oracle" else (None, None)
            if olab:
                d = dict(label=olab, p=1.0, oracle=True, place=oplace)
                self.tot["itr_dc_oracle"] += 1
            else:
                d = self._dc_diagnose(act, thought, obs)
            diags.append(d)
            if d["label"] not in ("a", "b") or d["p"] < self.tau_d:
                break
            pre = DC.prerequisite(self.env_name, d["label"], act, self.admissible, page)
            d["prerequisite"] = pre
            if not pre or pre in pre_done:
                break
            sr = self._dc_step(pre)
            self.tot["itr_dc_prereq"] += 1
            pre_done.append(pre); last_sr = sr
            self.trace.append((canon(self.env_name, pre, self.admissible), obs_hash(sr["obs"])))
            self.admissible = self.env.admissible_actions() if not sr["done"] else []
            page = self.env.state.get("page_type") if self.env_name == "webshop" else None
            if sr["done"]:
                break
            if RP.is_admissible(self.env_name, act, RP.adm_canon_set(self.env_name, self.admissible, page), page):
                self.recent_actions += pre_done
                sr2 = self._dc_step(act)
                self.tot["itr_dc_completed"] += 1
                rep.update(dc_diagnoses=diags, dc_prereqs=pre_done, dc_completed=True, dc_prefix=DC.done_first(pre_done, act))
                return sr2, act, len(pre_done) + 1
            obs = sr["obs"]
        if pre_done:
            self.recent_actions += pre_done[:-1]
            rep.update(dc_diagnoses=diags, dc_prereqs=pre_done, dc_completed=False, dc_prefix=DC.done_first(pre_done))
            return last_sr, pre_done[-1], len(pre_done)
        sr = self._dc_step(act)
        d = diags[-1] if diags else dict(label=None)
        lab = d.get("label")
        nt = DC.note(self.env_name, lab, act, holding=self.holding, sugg=(DC.suggestions(act, self.admissible) if lab == "f" else None)) if sr["invalid"] else None
        rep.update(dc_diagnoses=diags, dc_prereqs=[], dc_completed=False, dc_note=nt, dc_env_obs=(sr["obs"] if nt else None))
        if nt:
            self.tot["itr_dc_notes"] += 1
            sr = type(sr)(sr); sr["env_obs"] = sr["obs"]; sr["obs"] = nt
        return sr, act, 1

    def _dc_after_step(self, cmd, sr):
        a = (cmd or "").strip().lower()
        if sr["invalid"]:
            return sr
        if a.startswith("put ") or a.startswith("move "):
            self.holding = None
            return sr
        if not a.startswith("take "):
            return sr
        objs = DC.ALF_PHRASE.findall(a)
        if not objs:
            return sr
        self.holding = objs[0]
        task_obj = DC.target_object(self.goal)
        if not task_obj:
            return sr
        q = dict(qid="TARGET", id="TARGET", type="choice", text=DC.TARGET_Q.format(obj=objs[0]), options=["yes", "no"], label="target")
        try:
            with self.timer("reader"):
                ans, meta = self._reader().answer(f"Task: {self.goal}\nThe agent just took {objs[0]}.\nCurrent observation:\n{sr['obs']}", [q])
            p_no = float(ans[0]["probs"][1])
            self.tot["itr_dc_target_checks"] += 1; self.tot["reader_calls"] += 1; self.tot["reader_tokens"] += meta.get("tokens", 0)
        except Exception:
            self.tot["itr_dc_target_errors"] += 1
            return sr
        if p_no >= 0.8:
            self.tot["itr_dc_target_notes"] += 1
            sr = type(sr)(sr); sr["obs"] = sr["obs"] + f" (Note: the task asks for {task_obj}; {objs[0]} may not be it.)"; sr["target_p_no"] = p_no
        return sr

    def _menu_resolver(self, thought):
        def resolve(menu_text, action):
            opts = RP.parse_menu(menu_text)
            self.tot["itr_menu_events"] += 1
            if len(opts) < 2:
                return 0, dict(options=opts, reason="fewer than 2 options")
            q = dict(qid="MENU", id="MENU", type="choice", text=RP.MENU_QUESTION, options=[o for _, o in opts], label="menu")
            with self.timer("reader"):
                ans, meta = self._reader().answer(RP.menu_state(self.goal, thought, action, menu_text), [q])
            p = ans[0]["probs"]
            j = max(range(len(p)), key=p.__getitem__)
            self.tot["itr_menu_reader_calls"] += 1; self.tot["itr_menu_reader_tokens"] += meta.get("tokens", 0)
            self.tot["reader_calls"] += 1; self.tot["reader_tokens"] += meta.get("tokens", 0)
            self.tot["itr_menu_nonzero"] += int(opts[j][0] != 0)
            return opts[j][0], dict(options=[o for _, o in opts], probs=p, chosen=opts[j][0])
        return resolve

    def run(self):
        t_start = time.perf_counter()
        self.t_start = t_start
        env, rt = self.env, self.rt
        with self.timer("env"):
            r0 = env.reset(self.ep_id)
        self.goal, obs0 = r0["goal"], r0["obs"]
        self.task_type = r0.get("task_type")
        self.goal_info = rt.webshop_goal(self.ep_id) if self.env_name == "webshop" else None
        self.system = P.system_prompt(self.env_name)
        self.exemplars = rt.exemplars(self.env_name, self.task_type, self.ep_id)
        with self.timer("agent"):
            self.entities, ge = rt.agent.goal_entities(self.goal, P.GOAL_ENTITY_PROMPT)
        self._account(ge)
        self.obs, self.view, self.history = [], {}, []
        self.consec_skips, self.last_action_lp, self.last_thought = 0, None, ""
        self.qstate = dict(task=self.task_type)
        if self.env_name == "alfworld":
            self.qstate["receptacles"] = re.findall(r"(?:a|an) ([a-z]+ \d+)", obs0)
            self.qstate["visited"] = set()
        self.admissible = env.admissible_actions()
        rec = self._observe(obs0, None, None, [], 0)
        self.history.append(("obs", 0))
        with self.timer("env"):
            facts0 = env.ground_truth_facts()
        self._finish_obs_record(rec, None, facts0, 0)
        t, done, success, score, term = 0, False, False, 0.0, "step_limit"
        n_reads = 0
        cur = rec
        self.trace, self.recent_actions, self.last_hint_t = [], [], -100
        while t < self.step_limit:
            reply, act, calls = self._decide(cur, t)
            cur.setdefault("agent_calls", []).extend(calls)
            m = READ_RE.match(act or "")
            if m and n_reads < READ_CAP:
                n_reads += 1
                N = int(m.group(1))
                self.history.append(("agent", reply["text"]))
                if self.obs_mode == "never":
                    self.tot["read_denied"] += 1
                    self.history.append(("readres", (N, "read(N) is not available in this run.")))
                    cur.setdefault("reads", []).append(dict(N=N, denied=True))
                elif 0 <= N < len(self.obs):
                    if self.view.get(N) in ("full", "raw", "list"):
                        self.tot["rereads"] += 1
                    self.tot["reads"] += 1
                    self.history.append(("readres", (N, self.obs[N]["text"])))
                    cur.setdefault("reads", []).append(dict(N=N, L=self.obs[N]["L"]))
                else:
                    self.history.append(("readres", (N, f"There is no observation {N}.")))
                    cur.setdefault("reads", []).append(dict(N=N, invalid=True))
                continue
            self.history.append(("agent", reply["text"]))
            self.last_action_lp = reply.get("action_lp_mean")
            self.last_thought = reply.get("thought", "")
            self.last_asks = reply.get("asks", []) or []
            exec_act, rep = self._repair(act, reply, cur)
            if rep:
                cur["repair"] = rep
            if self.env_name == "alfworld":
                mm = re.match(r"^(?:go to|open) ([a-z]+ \d+)", (exec_act or "").lower())
                if mm:
                    self.qstate["visited"].add(mm.group(1))
            if self.env_name == "scienceworld" and hasattr(env, "resolver"):
                env.resolver = self._menu_resolver(reply.get("thought", "")) if self.s1_menu else None
            try:
                if rep and rep.get("rung") == "DC":
                    sr, exec_act, n_env = self._dc_execute(act, reply, cur, rep, self.step_limit - t)
                    t += n_env - 1
                else:
                    with self.timer("env"):
                        sr = env.step(exec_act or "")
            except Exception as e:
                cur["env_error"] = f"{type(e).__name__}: {e}"
                raise
            t += 1
            if self.repair_mode in ("dc", "dc_oracle") and self.env_name == "alfworld":
                sr = self._dc_after_step(exec_act, sr)
                if sr.get("target_p_no") is not None:
                    cur["target_check"] = dict(obj=self.holding, p_no=sr["target_p_no"])
            inv = bool(sr["invalid"])
            self.tot["invalid_actions"] += int(inv)
            self.tot["itr_exec_invalid"] += int(inv)
            info = sr.get("info", {}) or {}
            self.tot["ambiguity"] += int(bool(info.get("ambiguity_resolved")))
            cur["action"] = act
            cur["executed"] = exec_act
            cur["canon_action"] = canon(self.env_name, exec_act, self.admissible)
            cur["env"] = dict(reward=sr["reward"], score=sr["score"], done=sr["done"], success=sr["success"], invalid=sr["invalid"],
                              admissible_count=len(self.admissible))
            if info.get("menu_text"):
                cur["menu"] = dict(text=info.get("menu_text"), choice=info.get("menu_choice"), meta=info.get("menu_meta"))
            cur["step_type"] = self.env.action_type(exec_act or "")
            score = sr["score"] if self.env_name != "alfworld" else (100.0 if sr["success"] else 0.0)
            success = bool(sr["success"])
            repaired = bool(rep and rep.get("rung") in ("R1", "R2", "fuzzy"))
            self.fail_streak = self.fail_streak + 1 if inv else 0
            if rep:
                rep["executed_invalid"] = inv
            self.admissible = env.admissible_actions() if not sr["done"] else []
            with self.timer("env"):
                facts = env.ground_truth_facts()
            if sr["done"]:
                done = True
                term = "success" if success else ("failure" if self.env_name != "webshop" else "bought")
                self._close_record(cur)
                cur = dict(final_obs=sr["obs"], t=t)
                self.steps.append(cur)
                break
            self._close_record(cur)
            self.trace.append((cur["canon_action"], obs_hash(sr["obs"])))
            self.recent_actions.append(exec_act or "")
            prefix = annex = None
            if repaired:
                prefix = RP.executed_message(exec_act)
                self.tot["itr_msg_tokens"] += ntok(prefix)
            elif rep and rep.get("rung") in ("R3", "R4") and rep.get("list"):
                annex = RP.list_message(rep["list"]) if rep["rung"] == "R3" else RP.list_message(rep["list"], header="Commands available here")
                self.tot["itr_list_tokens"] += ntok(annex)
            elif rep and rep.get("rung") == "DC" and rep.get("dc_prefix"):
                prefix = rep["dc_prefix"]
                self.tot["itr_msg_tokens"] += ntok(prefix)
            stall = None
            if self.cfg.get("stall") and self._stall_check(t):
                self.tot["itr_stall_events"] += 1
                stall = self._stall_hint(sr["obs"], reply.get("thought", "") if reply else "")
                if stall:
                    self.last_hint_t = t
                    self.tot["itr_stall_hints"] += 1; self.tot["itr_stall_tokens"] += ntok(stall["text"])
                    annex = (annex + "\n" + stall["text"]) if annex else stall["text"]
            rec = self._observe(sr["obs"], exec_act, exec_act, [], t, prev_invalid=inv, repaired=repaired, prefix=prefix, annex=annex)
            if stall:
                rec["stall_hint"] = stall
            self.history.append(("obs", rec["obs_id"]))
            self._finish_obs_record(rec, sr, facts, t)
            cur = rec
        if not done:
            self._close_record(cur)
        wall = time.perf_counter() - t_start
        score_raw = score
        if self.env_name == "scienceworld":
            score = max(0.0, score)
        tot = {k: v for k, v in self.tot.items()}
        ep = dict(episode_id=self.ep_id, benchmark=self.env_name, method=self.method, seed=self.seed, tag=self.cfg.get("tag"),
                  success=success, score=score, score_raw=score_raw, steps=t, termination=term, goal=self.goal,
                  entities=self.entities, task_type=self.task_type, wall_time=wall, timings=self.timer.t,
                  repair_mode=self.repair_mode, obs_mode=self.obs_mode, L0=self.L0, tau_r=self.tau_r, fuzzy_thr=self.fuzzy_thr,
                  s1_menu=self.s1_menu, list_mode=self.list_mode, **tot)
        return ep, self.steps
