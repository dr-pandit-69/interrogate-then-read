import re, threading
from itr.agent import parse_reply
from itr.canonical import canon
from itr.common import ntok
from itr.gate.model import load_controller
from itr.episodes.base import READ_RE, obs_hash
from itr.analysis.replay_validity import valid
from itr.gate.reader_checks import build_checks, reader_state, check_features, render_closed_loop_card
from itr.analysis.load_runs import is_error_obs
from itr.episodes.plan_probe import PlanProbeEpisode

_CTRL, _LOCK = {}, threading.Lock()


def get_controller(path):
    with _LOCK:
        if path not in _CTRL:
            _CTRL[path] = load_controller(path)
        return _CTRL[path]


LOOP_COUNTERS = ("loop_reads", "loop_continues", "loop_cf", "loop_cf_agree", "loop_card_obs", "loop_raw_obs", "loop_full_obs", "loop_plan_fallback",
               "loop_plan_forced_completion", "loop_gated", "loop_card_tokens", "loop_obs_tokens_in_cards")


class ClosedLoopEpisode(PlanProbeEpisode):
    def __init__(self, env, env_name, ep_id, cfg, rt, seed):
        super().__init__(env, env_name, ep_id, cfg, rt, seed)
        self.gate = cfg.get("loop_gate", "lr")
        self.rules = tuple(cfg.get("loop_rules", ("p_error", "expectation_violated", "planned_invalid", "env_error")))
        self.cf_rate = float(cfg.get("cf_rate", 0.0))
        self.card_k, self.card_max = int(cfg.get("card_k", 3)), int(cfg.get("card_max_tokens", 40))
        self.raw_factor = float(cfg.get("raw_factor", 2.0))
        self.ctrl, self.theta = None, None
        if self.gate == "lr":
            self.ctrl = get_controller(cfg["loop_controller"])
            self.theta = float(cfg.get("loop_theta", self.ctrl.meta["theta"]))
        self.force_next = "first_step"
        for k in LOOP_COUNTERS:
            self.tot[k] = 0
        self.tot["loop_forced"] = {}

    def _observe(self, text, source, prev_action, asks, t):
        oid = len(self.obs)
        o = dict(id=oid, text=text, source=source, L=ntok(text), hash=obs_hash(text))
        self.obs.append(o)
        self.view[oid] = "full"
        return dict(obs_id=oid, L=o["L"], source_action=source, obs_hash=o["hash"], obs_text=text, view="full")

    def _force(self, why):
        self.tot["loop_forced"][why] = self.tot["loop_forced"].get(why, 0) + 1

    def _checks(self, cur, o, planned, pos):
        alts = self._alternatives(canon(self.env_name, planned, self.admissible), o["text"])
        qs = build_checks(self.goal, cur.get("source_action"), planned, alts, self.plan["expects"], pos,
                          seed_parts=(self.env_name, self.ep_id, self.seed, o["id"]))
        rd = self.rt.readers[self.cfg["reader"]]
        with self.timer("reader"):
            ans, meta = rd.answer(reader_state(self.goal, cur.get("source_action"), o["text"]), qs)
        self.tot["reader_tokens"] += meta.get("tokens", 0); self.tot["reader_calls"] += 1
        probs = [a["probs"] for a in ans]
        lp = (self.plan.get("action_lps") or [None] * pos)[pos - 1] if pos - 1 < len(self.plan.get("action_lps") or []) else None
        f, rules = check_features(self.env_name, qs, probs, o["text"], pos, self.env.action_type(planned or ""),
                                  [x["text"] for x in self.obs[:-1]], lp)
        return qs, probs, f, rules, meta, alts

    def _decide(self, cur, t):
        oid = cur["obs_id"]
        o = self.obs[oid]
        rec = cur.setdefault("closed_loop", {})
        forced, planned, pos = self.force_next, None, None
        self.force_next = None
        prev = self.steps[-2] if len(self.steps) >= 2 else None
        env_err = bool(prev is not None and is_error_obs(self.env_name, o["text"], (prev.get("env") or {}).get("invalid")))
        if forced is None:
            if self.plan is None or self.pj >= len(self.plan["actions"]):
                forced = "plan_exhausted"
            else:
                planned, pos = self.plan["actions"][self.pj], self.pj + 1
                page = self.env.state.get("page_type") if self.env_name == "webshop" else None
                if READ_RE.match(planned or ""):
                    forced = "planned_read"
                elif "planned_invalid" in self.rules and not valid(self.env_name, planned, self._adm_canon(), page):
                    forced = "planned_invalid"
                elif "env_error" in self.rules and env_err:
                    forced = "env_error"
        rec.update(planned=planned, pos=pos, env_error=env_err)
        decision, qs, probs = "read", None, None
        if forced is None:
            if self.gate == "open_loop":
                decision = "continue"
            elif self.gate == "env_rules":
                decision = "read" if env_err else "continue"
                if env_err:
                    forced = "env_error"
            else:
                qs, probs, f, rules, meta, alts = self._checks(cur, o, planned, pos)
                self.tot["loop_gated"] += 1
                rules = [r for r in rules if r in self.rules]
                rec.update(questions=[dict(qid=q["qid"], text=q["text"], options=q["options"]) for q in qs], answers=probs,
                           features=f, rules=rules, alternatives=alts, reader_tokens=meta.get("tokens"), reader_latency=meta.get("latency"))
                if rules:
                    forced = rules[0]
                elif self.gate == "rules":
                    decision = "continue"
                elif self.gate == "thresh":
                    decision = "continue" if f["exp_min"] >= float(self.cfg.get("loop_tau", 0.5)) else "read"
                    rec["score"] = f["exp_min"]
                elif self.gate == "lr":
                    with self.timer("controller"):
                        p = self.ctrl.predict_one(f)
                    rec.update(p_hat=p, theta=self.theta)
                    decision = "continue" if p <= self.theta else "read"
        if forced:
            self._force(forced)
        rec.update(decision=decision, forced=forced)
        if decision == "continue":
            return self._continue(cur, o, planned, pos, qs, probs, rec)
        return self._read(cur, o, t, forced or "gate", rec)

    def _continue(self, cur, o, planned, pos, qs, probs, rec):
        self.tot["loop_continues"] += 1
        if qs is not None:
            card = render_closed_loop_card(o["id"], o["source"], o["L"], qs, probs, k=self.card_k, max_tokens=self.card_max)
            cl = ntok(card)
            o["card"] = card
            view = "raw" if o["L"] < self.raw_factor * cl else "card"
            rec.update(card=card, card_len=cl)
            if view == "card":
                self.tot["loop_card_tokens"] += cl; self.tot["loop_obs_tokens_in_cards"] += o["L"]
        else:
            view = "raw"
        self.view[o["id"]] = view
        self.tot["loop_card_obs" if view == "card" else "loop_raw_obs"] += 1
        rec["view"] = view
        calls = []
        if self.cf_rate and self.rng.random() < self.cf_rate:
            r = self._agent(self.history, {o["id"]: "full"}, role="cf", aux=True)
            a_c = canon(self.env_name, r["action"], self.admissible)
            p_c = canon(self.env_name, planned, self.admissible)
            rec["cf"] = dict(action=r["action"], canon=a_c, planned_canon=p_c, agree=int(a_c == p_c))
            self.tot["loop_cf"] += 1; self.tot["loop_cf_agree"] += int(a_c == p_c)
            calls.append(r)
        L = len(self.plan["actions"])
        self.pj += 1
        reply = dict(role="continue", text=f"Thought: Continuing my plan.\nAction: {planned}", action=planned,
                     thought="", asks=[], action_lp_mean=None, synthetic=True)
        return reply, planned, calls

    def _read(self, cur, o, t, reason, rec):
        self.tot["loop_reads"] += 1
        self.view[o["id"]] = "full"
        self.tot["loop_full_obs"] += 1
        rec["view"] = "full"
        pc = self._plan_call(reason, t, aux=False)
        calls = [pc]
        if not pc["actions"]:
            if pc.get("finish") == "length":
                msgs, _ = self._plan_messages()
                partial = pc["text"].rstrip()
                cm = msgs + [{"role": "assistant", "content": partial + "\nPlan:"}]
                with self.timer("agent"):
                    r2 = self.rt.agent.chat(cm, max_tokens=64, stop=["\n"], logprobs=False,
                                            extra={"continue_final_message": True, "add_generation_prompt": False})
                self._account(r2)
                self.tot["loop_plan_forced_completion"] += 1
                acts = [a.strip() for a in r2["text"].split("|") if a.strip()][: self.K]
                pc["text"] = partial + "\nPlan: " + " | ".join(acts)
                pc["actions"] = acts
                pc["action_lps"] = [None] * len(acts)
            if not pc["actions"]:
                _, act, _, _, _ = parse_reply(pc["text"])
                pc["actions"], pc["action_lps"] = [act], [None]
                self.tot["loop_plan_fallback"] += 1
        self.plan, self.pj = pc, 1
        act = pc["actions"][0]
        if READ_RE.match(act or ""):
            self.force_next = "after_read"
        rec.update(plan_id=pc["plan_id"], plan=pc["actions"], expects=pc["expects"])
        hist = (f"Thought: {pc['thought']}\n" if pc.get("thought") else "") + f"Action: {act}"
        reply = dict(pc, text=hist, plan_text=pc["text"], action=act, asks=[], action_lp_mean=(pc["action_lps"] or [None])[0])
        return reply, act, calls

    def run(self):
        ep, steps = super().run()
        ep["loop_gate"], ep["loop_theta"], ep["loop_rules"] = self.gate, self.theta, list(self.rules)
        ep["calls_le_steps_plus_1"] = bool(ep["agent_calls"] <= ep["steps"] + 1 + self.tot.get("reads", 0)
                                           + self.tot.get("loop_plan_forced_completion", 0) + self.tot.get("forced_action_completions", 0))
        return ep, steps
