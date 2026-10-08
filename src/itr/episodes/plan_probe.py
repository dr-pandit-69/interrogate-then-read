import re
from itr.episodes.base import Episode, READ_RE, CTX_LIMIT
from itr.canonical import canon, norm, _alf_syn, _sci_syn
from itr.common import ntok
from itr.cards.questions import _rank_by_overlap
from itr.analysis.replay_validity import valid
from itr.prompts.closed_loop import with_plan_instruction, plan_instruction, parse_plan, PLAN_MAX_TOKENS

PLAN_COUNTERS = ("plan_calls", "plan_prompt_tokens", "plan_cached_tokens", "plan_decode_tokens", "plan_parse_fail", "plan_truncated",
                 "plan_ctx_drops", "probe_cont", "probe_cont_agree", "probe_plan", "probe_plan_agree")


def plan_action_lps(raw_text, lp_content, actions):
    if not lp_content or not actions:
        return [None] * len(actions)
    toks = [c.get("token", "") for c in lp_content]
    lps = [c.get("logprob", 0.0) for c in lp_content]
    full = "".join(toks)
    m = re.search(r"(?:plan|action)\s*:", full, re.I)
    pos0 = m.end() if m else 0
    starts = []
    p = 0
    for tk in toks:
        starts.append(p); p += len(tk)
    out, cur = [], pos0
    for a in actions:
        i = full.find(a, cur)
        if i < 0:
            out.append(None); continue
        j = i + len(a)
        sel = [lp for st, tk, lp in zip(starts, toks, lps) if st + len(tk) > i and st < j]
        out.append(sum(sel) / len(sel) if sel else None)
        cur = j
    return out


class PlanProbeEpisode(Episode):
    def __init__(self, env, env_name, ep_id, cfg, rt, seed):
        super().__init__(env, env_name, ep_id, cfg, rt, seed)
        self.K = int(cfg.get("plan_k", 5))
        self.M = int(cfg.get("plan_m", 3))
        self.fmt = cfg.get("plan_format", "plan")
        self.plan, self.pj, self.replan_next = None, 0, "start"
        self.plans_log = []
        for k in PLAN_COUNTERS:
            self.tot[k] = 0

    def _plan_messages(self):
        instr = plan_instruction(self.env_name, self.K, self.M, self.fmt)
        budget = CTX_LIMIT - PLAN_MAX_TOKENS - 400 - ntok(instr)
        override = {}
        msgs = self._messages(self.history, override)
        total = sum(ntok(m["content"]) + 6 for m in msgs)
        dropped = 0
        if total > budget:
            for kind, val in self.history:
                if total <= budget:
                    break
                if kind == "obs" and override.get(val, self.view[val]) not in ("dropped", "masked"):
                    before = ntok(self._render(self.obs[val], override.get(val, self.view[val])))
                    override[val] = "dropped"
                    total -= before - ntok(self._render(self.obs[val], "dropped"))
                    dropped += 1
            msgs = self._messages(self.history, override)
        return with_plan_instruction(msgs, self.env_name, self.K, self.M, self.fmt), dropped

    def _plan_call(self, reason, t, aux=True):
        msgs, dropped = self._plan_messages()
        with self.timer("plan" if aux else "agent"):
            r = self.rt.agent.chat(msgs, max_tokens=PLAN_MAX_TOKENS, logprobs=True)
        self._account(r, aux=aux)
        if dropped and not aux:
            self.tot["truncations"] += 1
        T = self.tot
        T["plan_calls"] += 1; T["plan_prompt_tokens"] += r["prompt_tokens"]; T["plan_cached_tokens"] += r["cached_tokens"]
        T["plan_decode_tokens"] += r["completion_tokens"]; T["plan_ctx_drops"] += int(dropped > 0)
        T["plan_truncated"] += int(r.get("finish") == "length")
        clean = re.sub(r"<think>.*?</think>", "", r["text"], flags=re.S).strip()
        pp = parse_plan(clean, self.K, self.M, self.fmt)
        T["plan_parse_fail"] += int(not pp["parse_ok"])
        lps = plan_action_lps(r["text"], r.get("logprobs"), pp["actions"])
        rec = dict(role="plan" if aux else "main", plan_id=len(self.plans_log), reason=reason, t=t, obs_id=len(self.obs) - 1, text=clean,
                   thought=pp["thought"], actions=pp["actions"], action_lps=lps, expects=[list(e) for e in pp["expects"]],
                   parse_ok=pp["parse_ok"], fallback=pp["fallback"], prompt_tokens=r["prompt_tokens"], cached_tokens=r["cached_tokens"],
                   completion_tokens=r["completion_tokens"], latency=r["latency"], ttft=r.get("ttft"), finish=r.get("finish"), dropped=dropped,
                   max_tokens=PLAN_MAX_TOKENS)
        self.plans_log.append({k: v for k, v in rec.items() if k != "role"})
        return rec

    def _adm_canon(self):
        if self.env_name == "webshop":
            if self.env.state.get("page_type") == "init":
                return None
            return {canon("webshop", a) for a in self.admissible}
        f = _alf_syn if self.env_name == "alfworld" else _sci_syn
        return {f(norm(a)) for a in self.admissible}

    def _alternatives(self, planned_c, obs_text, k=3):
        pool = []
        for a in self.admissible:
            if self.env_name == "webshop":
                if a.startswith("search["):
                    continue
                c = canon("webshop", a)
            else:
                c = (_alf_syn if self.env_name == "alfworld" else _sci_syn)(norm(a))
            if c != planned_c:
                pool.append(a)
        return _rank_by_overlap(pool, self.entities, k, obs_text)

    def _probe(self, kind, j, planned, act, a_c, cur, adm_c, page):
        p_c = canon(self.env_name, planned, self.admissible)
        e = dict(kind=kind, plan_id=self.plan["plan_id"], pos=j + 1, plan_len=len(self.plan["actions"]), planned=planned,
                 planned_canon=p_c, planned_valid=bool(valid(self.env_name, planned, adm_c, page)), stepwise=act, stepwise_canon=a_c,
                 agree=int(p_c == a_c), steps_since_call=j, planned_type=self.env.action_type(planned or ""),
                 step_type=self.env.action_type(act or ""), planned_lp=(self.plan["action_lps"] or [None] * (j + 1))[j],
                 plan_reason=self.plan["reason"], plan_parse_ok=self.plan["parse_ok"])
        if kind == "cont":
            e["expects"] = self.plan["expects"]
            e["alternatives"] = self._alternatives(p_c, cur.get("obs_text") or "")
        return e

    def _decide(self, cur, t):
        r = self._agent(self.history)
        act = r["action"]
        if READ_RE.match(act or ""):
            return r, act, [r]
        calls = [r]
        a_c = canon(self.env_name, act, self.admissible)
        adm_c = self._adm_canon()
        page = self.env.state.get("page_type") if self.env_name == "webshop" else None
        probes = cur.setdefault("probe", [])
        reason = self.replan_next
        if reason is None and self.plan is not None and self.pj < len(self.plan["actions"]):
            e = self._probe("cont", self.pj, self.plan["actions"][self.pj], act, a_c, cur, adm_c, page)
            probes.append(e)
            self.tot["probe_cont"] += 1; self.tot["probe_cont_agree"] += e["agree"]
            if e["agree"]:
                self.pj += 1
                self.replan_next = "exhausted" if self.pj >= len(self.plan["actions"]) else None
                return r, act, calls
            reason = "diverged"
        elif reason is None:
            reason = "exhausted"
        pc = self._plan_call(reason, t)
        calls.append(pc)
        self.plan = pc
        if not pc["actions"]:
            self.plan = dict(pc, actions=[act], action_lps=[None], empty=True)
            probes.append(dict(kind="plan", plan_id=pc["plan_id"], pos=1, plan_len=1, planned=None, empty_plan=True, stepwise=act,
                               stepwise_canon=a_c, agree=0, step_type=self.env.action_type(act or ""), plan_reason=reason))
            self.pj, self.replan_next = 1, "exhausted"
            return r, act, calls
        e = self._probe("plan", 0, pc["actions"][0], act, a_c, cur, adm_c, page)
        probes.append(e)
        self.tot["probe_plan"] += 1; self.tot["probe_plan_agree"] += e["agree"]
        if e["agree"]:
            self.pj = 1
            self.replan_next = "exhausted" if len(pc["actions"]) == 1 else None
        else:
            self.pj = len(pc["actions"])
            self.replan_next = "p1_diverged"
        return r, act, calls

    def run(self):
        ep, steps = super().run()
        ep["plans"] = self.plans_log
        ep["plan_k"], ep["plan_m"], ep["plan_max_tokens"], ep["plan_format"] = self.K, self.M, PLAN_MAX_TOKENS, self.fmt
        return ep, steps
