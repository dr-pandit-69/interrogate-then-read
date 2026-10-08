import hashlib, json, math, random, re, time, traceback
from concurrent.futures import ThreadPoolExecutor
from itr.prompts import base as P
from itr.agent import parse_reply, action_logprob
from itr.cards.base import render_card
from itr.canonical import canon
from itr.common import ntok, stable_seed, Timer, content_words
from itr.gate.features import answer_features, context_features
from itr.cards.questions import build_questions, ground_truth, webshop_budget

CTX_LIMIT = 32768
CTX_BUDGET = CTX_LIMIT - 128 - 400
CTX_ERR_RE = re.compile(r"maximum context length is (\d+) tokens.*?requested (\d+) output tokens.*?at least (\d+) input tokens", re.S)
READ_CAP = 5
READ_RE = re.compile(r"^\s*read\s*\(\s*(\d+)\s*\)\s*$", re.I)
CARD_METHODS = {"itr", "itr_crc", "thresh", "rawgate", "self_reader", "rand", "never", "llm_read", "behaviour", "onpolicy"}
GATED = {"itr", "itr_crc", "thresh", "rawgate", "self_reader", "rand", "onpolicy"}


def obs_hash(t):
    return hashlib.sha1((t or "").encode()).hexdigest()[:16]


class Episode:
    def __init__(self, env, env_name, ep_id, cfg, rt, seed):
        self.env, self.env_name, self.ep_id, self.cfg, self.rt, self.seed = env, env_name, ep_id, cfg, rt, seed
        self.method = cfg["method"]
        self.rng = random.Random(stable_seed("ep", env_name, ep_id, self.method, seed, cfg.get("tag", "")))
        self.step_limit = cfg.get("step_limit") or env.step_limit
        self.timer = Timer()
        self.tot = dict(agent_calls=0, prompt_tokens=0, cached_tokens=0, decode_tokens=0, reader_tokens=0, reader_calls=0,
                        summarizer_prompt_tokens=0, summarizer_decode_tokens=0, summarizer_calls=0, selfreader_prompt_tokens=0,
                        selfreader_cached_tokens=0, selfreader_calls=0, selfreader_requests=0, selfreader_prompt_tokens_raw=0, selfreader_cached_tokens_raw=0,
                        selfreader_pad_tokens=0, selfreader_cache_misses=0, reads=0, rereads=0, forced_reads=0, gate_reads=0,
                        skips=0, truncations=0, parse_failures=0, think_leaks=0, reader_flags=0, ambiguity=0,
                        invalid_actions=0, read_denied=0, aux_agent_calls=0, aux_prompt_tokens=0, aux_cached_tokens=0,
                        aux_decode_tokens=0)
        self.steps = []

    def _account(self, r, aux=False):
        if aux:
            self.tot["aux_agent_calls"] += 1; self.tot["aux_prompt_tokens"] += r["prompt_tokens"]
            self.tot["aux_cached_tokens"] += r["cached_tokens"]; self.tot["aux_decode_tokens"] += r["completion_tokens"]
            return
        self.tot["agent_calls"] += 1
        self.tot["prompt_tokens"] += r["prompt_tokens"]
        self.tot["cached_tokens"] += r["cached_tokens"]
        self.tot["decode_tokens"] += r["completion_tokens"]

    def _render(self, o, view):
        if view in ("full", "raw"):
            return o["text"]
        if view == "card":
            return o["card"]
        if view == "card+full":
            return o["card"] + "\n" + o["text"]
        if view == "summary":
            return o["summary"]
        if view == "masked":
            return f"[observation {o['id']} omitted]"
        if view == "dropped":
            return f"[observation {o['id']} dropped: context limit]"
        raise ValueError(view)

    def _messages(self, history, override=None):
        override = override or {}
        msgs = [{"role": "system", "content": self.system}]
        first = True
        for kind, val in history:
            if kind == "obs":
                v = override.get(val, self.view[val])
                body = self._render(self.obs[val], v)
                if first:
                    msgs.append({"role": "user", "content": f"{self.exemplars}\n\nNow it is your turn.\nTask: {self.goal}\nObservation: {body}"})
                    first = False
                else:
                    msgs.append({"role": "user", "content": f"Observation: {body}"})
            elif kind == "agent":
                msgs.append({"role": "assistant", "content": val})
            elif kind == "readres":
                n, txt = val
                msgs.append({"role": "user", "content": f"Observation: [obs {n} full text]\n{txt}"})
        return msgs

    def _fit_context(self, history, override=None, extra=0, drop_reads=False):
        override = dict(override or {})
        msgs = self._messages(history, override)
        total = sum(ntok(m["content"]) + 6 for m in msgs)
        budget = CTX_BUDGET - extra
        if total <= budget:
            return msgs, override, 0
        dropped = 0
        for kind, val in history:
            if total <= budget:
                break
            if kind == "obs" and override.get(val, self.view[val]) not in ("dropped", "masked"):
                before = ntok(self._render(self.obs[val], override.get(val, self.view[val])))
                override[val] = "dropped"
                total -= before - ntok(self._render(self.obs[val], "dropped"))
                dropped += 1
        msgs = self._messages(history, override)
        if drop_reads and total > budget:
            for m in msgs:
                if total <= budget:
                    break
                c = m["content"]
                if m["role"] == "user" and c.startswith("Observation: [obs ") and " full text]\n" in c:
                    head = c.split("\n", 1)[0]
                    new = head.replace(" full text]", " full text dropped to fit the context]")
                    total -= ntok(c) - ntok(new)
                    m["content"] = new
                    dropped += 1
        return msgs, override, dropped

    def _chat_fit(self, history, override=None):
        extra = 0
        for attempt in range(4):
            msgs, ov, dropped = self._fit_context(history, override, extra, drop_reads=attempt > 0)
            try:
                with self.timer("agent"):
                    r = self.rt.agent.chat(msgs)
                if extra:
                    self.tot["ctx_refits"] = self.tot.get("ctx_refits", 0) + 1
                return msgs, ov, dropped, r
            except RuntimeError as e:
                if "maximum context length" not in str(e) or attempt == 3:
                    raise
                m = CTX_ERR_RE.search(str(e))
                extra += ((int(m.group(2)) + int(m.group(3)) - int(m.group(1))) if m else 512) + 256 * 4 ** attempt

    def _agent(self, history, override=None, role="main", aux=False):
        msgs, ov, dropped, r = self._chat_fit(history, override)
        if dropped:
            self.tot["truncations"] += 1
        self._account(r, aux=aux)
        th, act, asks, leak, pf = parse_reply(r["text"])
        forced = False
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
        self.tot["parse_failures"] += int(pf) if not aux else 0
        self.tot["think_leaks"] += int(leak) if not aux else 0
        slp, mlp = action_logprob(r["text"], r.get("logprobs"), act)
        clean = re.sub(r"<think>.*?</think>", "", r["text"], flags=re.S).strip()
        return dict(role=role, text=clean, thought=th, action=act, asks=asks, think_leak=leak, parse_fail=pf, forced_action=forced,
                    action_lp_sum=slp, action_lp_mean=mlp, prompt_tokens=r["prompt_tokens"], cached_tokens=r["cached_tokens"],
                    completion_tokens=r["completion_tokens"], latency=r["latency"], ttft=r.get("ttft"), dropped=dropped,
                    finish=r.get("finish"))

    def _reader_state(self, prev_action, text):
        return f"Goal: {self.goal}\nPrevious action: {prev_action or 'none (episode start)'}\nObservation:\n{text}"

    def _make_card(self, o, prev_action, asks, reader_name=None, self_reader=False):
        st = self._state_for_questions()
        ctx = dict(goal=self.goal, entities=self.entities, prev_action=prev_action, admissible=self.admissible, obs=o["text"])
        qs = build_questions(self.env_name, ctx, st, asks=asks, generic_only=self.cfg.get("generic_only", False),
                             seed_parts=(self.env_name, self.ep_id, self.seed, o["id"]))
        state = self._reader_state(prev_action, o["text"])
        if self_reader:
            with self.timer("reader"):
                ans, u, flags = self.rt.agent.self_read(state, qs, executor=self.rt.pool)
            self.tot["selfreader_prompt_tokens"] += u["prompt_tokens"]; self.tot["selfreader_cached_tokens"] += u["cached_tokens"]
            self.tot["selfreader_calls"] += u["calls"]; self.tot["selfreader_requests"] += u["requests"]
            self.tot["selfreader_prompt_tokens_raw"] += u["prompt_tokens_raw"]
            self.tot["selfreader_cached_tokens_raw"] += u["cached_tokens_raw"]
            self.tot["selfreader_pad_tokens"] += u["pad_tokens"]; self.tot["selfreader_cache_misses"] += u["cache_misses"]
            self.tot["prompt_tokens"] += u["prompt_tokens"]; self.tot["cached_tokens"] += u["cached_tokens"]
            self.tot["decode_tokens"] += u["completion_tokens"]; self.tot["agent_calls"] += u["calls"]
            meta = dict(reader="self", tokens=u["prompt_tokens"], uncached=u["prompt_tokens"] - u["cached_tokens"],
                        tokens_raw=u["prompt_tokens_raw"], cached_raw=u["cached_tokens_raw"], requests=u["requests"],
                        pad=u["pad_tokens"], latency=u["latency"], flags=flags)
        else:
            rd = self.rt.readers[reader_name or self.cfg["reader"]]
            with self.timer("reader"):
                ans, meta = rd.answer(state, qs)
            meta["reader"] = reader_name or self.cfg["reader"]
            self.tot["reader_tokens"] += meta.get("tokens", 0); self.tot["reader_calls"] += 1
            flags = meta.get("flags", 0)
        self.tot["reader_flags"] += flags
        ans = self._maybe_inject(qs, ans)
        card = render_card(o["id"], o["source"], o["L"], o["text"], qs, ans)
        return qs, ans, card, meta

    def _maybe_inject(self, qs, ans):
        eps = self.cfg.get("inject_eps", 0.0)
        if not eps:
            return ans
        from itr.episodes.error_injection import corrupt
        return [dict(a, probs=corrupt(q, a["probs"], self.rng, self.cfg.get("inject_mode", "confident"))) if self.rng.random() < eps else a
                for q, a in zip(qs, ans)]

    def _state_for_questions(self):
        st = dict(self.qstate)
        if self.env_name == "webshop":
            st.update(page_type=self.env.state.get("page_type"), asins=self.env.state.get("asins", []),
                      option_types=self.env.state.get("option_types", {}), goal_info=self.goal_info)
        return st

    def _gate(self, o, qs, ans, feats, t, forced):
        m = self.method
        if forced:
            return "read", None, None, forced
        if m in ("itr", "onpolicy", "self_reader"):
            ctrl = self.rt.controller
            with self.timer("controller"):
                p = ctrl.predict_one(feats)
            thr = self.cfg["lambda"] * (o["L"] / self.cfg["L_bar"])
            return ("read" if p >= thr else "skip"), p, thr, None
        if m == "itr_crc":
            with self.timer("controller"):
                p = self.rt.controller.predict_one(feats)
            thr = self.cfg["theta"]
            return ("read" if p >= thr else "skip"), p, thr, None
        if m == "thresh":
            with self.timer("controller"):
                mc = min(max(a["probs"]) for a in ans) if ans else 1.0
            thr = self.cfg["tau"]
            return ("read" if mc < thr else "skip"), mc, thr, None
        if m == "rawgate":
            with self.timer("controller"):
                s = self.rt.rawgate.score(self.goal, o["source"] or "", o["text"])
            thr = self.cfg["rg_threshold"]
            return ("read" if s >= thr else "skip"), s, thr, None
        if m == "rand":
            u = self.rng.random()
            return ("read" if u < self.cfg["rand_rate"] else "skip"), u, self.cfg["rand_rate"], None
        return "skip", None, None, None

    def _observe(self, text, source, prev_action, asks, t):
        oid = len(self.obs)
        o = dict(id=oid, text=text, source=source, L=ntok(text), hash=obs_hash(text))
        self.obs.append(o)
        rec = dict(obs_id=oid, L=o["L"], source_action=source, obs_hash=o["hash"], obs_text=text)
        m = self.method
        if m == "full" or m.startswith("mask"):
            self.view[oid] = "full"; rec["view"] = "full"
            return rec
        if m == "summ":
            k = self.cfg["summ_k"]
            if o["L"] <= k:
                o["summary"] = text; self.view[oid] = "raw"
            else:
                with self.timer("summarizer"):
                    s, r = self.rt.summarizer.summarize(P.SUMMARIZER_PROMPT.format(goal=self.goal, a=prev_action or "none", o=text, k=k), k)
                o["summary"] = s or "(empty summary)"; self.view[oid] = "summary"
                self.tot["summarizer_prompt_tokens"] += r["prompt_tokens"]; self.tot["summarizer_decode_tokens"] += r["completion_tokens"]
                self.tot["summarizer_calls"] += 1
                rec["summary"] = o["summary"]; rec["summ_tokens"] = r["completion_tokens"]
            rec["view"] = self.view[oid]
            return rec
        if m == "s1_acts":
            self.view[oid] = "full"; rec["view"] = "full"
            return rec
        qs, ans, card, meta = self._make_card(o, prev_action, asks, self_reader=(m == "self_reader"))
        o["card"] = card; o["card_len"] = ntok(card)
        o["qs"], o["ans"] = qs, ans
        for rn in self.cfg.get("alt_readers", []):
            rd = self.rt.readers[rn]
            with self.timer("reader_alt"):
                a2, m2 = rd.answer(self._reader_state(prev_action, text), qs)
            rec.setdefault("alt_cards", {})[rn] = render_card(o["id"], o["source"], o["L"], o["text"], qs, a2)
            rec.setdefault("alt_answers", {})[rn] = [a["probs"] for a in a2]
            rec.setdefault("alt_reader_tokens", {})[rn] = m2.get("tokens")
        rec.update(questions=[dict(id=q["id"], qid=q["qid"], type=q["type"], text=q["text"], options=q["options"], perm=q["perm"],
                                   checkable=q["checkable"]) for q in qs],
                   answers=[a["probs"] for a in ans], card=card, card_len=o["card_len"], reader=meta.get("reader"),
                   reader_tokens=meta.get("tokens"), reader_latency=meta.get("latency"), reader_flags=meta.get("flags", 0))
        af = answer_features(qs, ans)
        prev = self.steps[-1] if self.steps else None
        cf = context_features(self.env_name, text, o["L"], self.cfg.get("L_bar", 100.0), t, self.step_limit, self.consec_skips,
                              self.tot["reads"] + self.tot["gate_reads"], [x["text"] for x in self.obs[:-1]],
                              self.env.action_type(prev_action) if prev_action else "start",
                              self.last_action_lp, self.last_thought, af.get("_g6_top"))
        feats = {k: v for k, v in {**af, **cf}.items() if not k.startswith("_")}
        rec["features"] = feats
        o["feats"] = feats
        short = o["L"] <= o["card_len"]
        rules = []
        for q, a in zip(qs, ans):
            if q["qid"] == "G2" and a["probs"][q["options"].index("yes")] > 0.5:
                rules.append("G2_error")
        if oid == 0:
            rules.append("first_obs")
        if short:
            rules.append("short")
        safety_on = m in GATED and not self.cfg.get("no_safety", False)
        forced = None
        if short:
            forced = "short"
        elif safety_on and rules:
            forced = rules[0]
        rec["safety_rules"] = rules
        if m in ("never", "llm_read"):
            view = "raw" if short else "card"
            rec.update(decision="read" if short else "skip", view=view, safety=("short" if short else None))
        elif m == "behaviour":
            view = "raw" if short else "card+full"
            rec.update(decision="read", view=view, safety="behaviour")
        else:
            with self.timer("controller"):
                dec, p, thr, rule = self._gate(o, qs, ans, feats, t, forced)
            view = ("raw" if short else "card+full") if dec == "read" else "card"
            rec.update(decision=dec, p_hat=p, threshold=thr, safety=rule, view=view)
            if dec == "read":
                if rule:
                    self.tot["forced_reads"] += 1
                else:
                    self.tot["gate_reads"] += 1
                self.consec_skips = 0
            else:
                self.tot["skips"] += 1; self.consec_skips += 1
        self.view[oid] = view
        return rec

    def run(self):
        t_start = time.perf_counter()
        self.t_start = t_start
        env, rt = self.env, self.rt
        with self.timer("env"):
            r0 = env.reset(self.ep_id)
        self.goal, obs0 = r0["goal"], r0["obs"]
        self.task_type = r0.get("task_type")
        self.goal_info = None
        if self.env_name == "webshop":
            self.goal_info = rt.webshop_goal(self.ep_id)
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
        asks, n_reads = [], 0
        cur = rec
        s1_hist = []
        while t < self.step_limit:
            calls = []
            if self.method == "s1_acts":
                act, meta = self._s1_action(s1_hist)
                calls.append(meta)
                reply = None
            else:
                reply, act, calls = self._decide(cur, t)
            cur.setdefault("agent_calls", []).extend(calls)
            m = READ_RE.match(act or "")
            if m and n_reads < READ_CAP and self.method != "s1_acts":
                n_reads += 1
                N = int(m.group(1))
                self.history.append(("agent", reply["text"]))
                if self.method == "never":
                    self.tot["read_denied"] += 1
                    self.history.append(("readres", (N, "read(N) is not available in this run.")))
                    cur.setdefault("reads", []).append(dict(N=N, denied=True))
                elif 0 <= N < len(self.obs):
                    if self.view.get(N) in ("full", "raw", "card+full"):
                        self.tot["rereads"] += 1
                    self.tot["reads"] += 1
                    self.history.append(("readres", (N, self.obs[N]["text"])))
                    cur.setdefault("reads", []).append(dict(N=N, L=self.obs[N]["L"]))
                else:
                    self.history.append(("readres", (N, f"There is no observation {N}.")))
                    cur.setdefault("reads", []).append(dict(N=N, invalid=True))
                continue
            if reply is not None:
                self.history.append(("agent", reply["text"]))
                self.last_action_lp = reply.get("action_lp_mean")
                self.last_thought = reply.get("thought", "")
                asks = reply.get("asks", [])
            if self.env_name == "alfworld":
                mm = re.match(r"^(?:go to|open) ([a-z]+ \d+)", (act or "").lower())
                if mm:
                    self.qstate["visited"].add(mm.group(1))
            try:
                with self.timer("env"):
                    sr = env.step(act or "")
            except Exception as e:
                cur["env_error"] = f"{type(e).__name__}: {e}"
                raise
            t += 1
            self.tot["invalid_actions"] += int(sr["invalid"])
            self.tot["ambiguity"] += int(bool(sr.get("info", {}).get("ambiguity_resolved")))
            cur["action"] = act
            cur["canon_action"] = canon(self.env_name, act, self.admissible)
            cur["env"] = dict(reward=sr["reward"], score=sr["score"], done=sr["done"], success=sr["success"], invalid=sr["invalid"],
                              admissible_count=len(self.admissible))
            cur["step_type"] = self.env.action_type(act or "")
            score = sr["score"] if self.env_name != "alfworld" else (100.0 if sr["success"] else 0.0)
            success = bool(sr["success"])
            s1_hist.append(act)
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
            rec = self._observe(sr["obs"], act, act, asks, t)
            self.history.append(("obs", rec["obs_id"]))
            self._finish_obs_record(rec, sr, facts, t)
            cur = rec
        if not done:
            self._close_record(cur)
        wall = time.perf_counter() - t_start
        if self.env_name == "scienceworld":
            score_raw = score
            score = max(0.0, score)
        else:
            score_raw = score
        ep = dict(episode_id=self.ep_id, benchmark=self.env_name, method=self.method, seed=self.seed, tag=self.cfg.get("tag"),
                  success=success, score=score, score_raw=score_raw, steps=t, termination=term, goal=self.goal,
                  entities=self.entities, task_type=self.task_type, wall_time=wall, timings=self.timer.t, **self.tot)
        return ep, self.steps

    def _decide(self, cur, t):
        m = self.method
        oid = cur.get("obs_id")
        if m == "behaviour":
            hist = self.history
            ov_hist = {i: ("card" if self.view[i] == "card+full" and i != 0 else self.view[i]) for i in range(len(self.obs)) if i != oid}
            rR = self._agent(hist, {**ov_hist, oid: self.view[oid]}, role="R")
            calls = [rR]
            short = cur.get("view") == "raw"
            if short:
                rS = dict(rR, role="S", same_as_R=True)
            else:
                rS = self._agent(hist, {**ov_hist, oid: "card"}, role="S", aux=True)
                calls.append(rS)
            for rn, alt_card in cur.get("alt_cards", {}).items():
                o = self.obs[oid]; saved = o["card"]; o["card"] = alt_card
                rX = self._agent(hist, {**ov_hist, oid: "card"}, role=f"S:{rn}", aux=True)
                o["card"] = saved
                calls.append(rX)
            cur["a_R"], cur["a_S"] = rR["action"], rS["action"]
            cur["canon_R"] = canon(self.env_name, rR["action"], self.admissible)
            cur["canon_S"] = canon(self.env_name, rS["action"], self.admissible)
            cur["label"] = int(cur["canon_R"] != cur["canon_S"])
            for c in calls:
                c["canon"] = canon(self.env_name, c["action"], self.admissible)
            if oid != 0 and self.view[oid] == "card+full":
                self.view[oid] = "card"
            return rR, rR["action"], calls
        if m.startswith("mask"):
            w = self.cfg["mask_w"]
            ov = {i: ("masked" if (oid - i) >= w else "full") for i in range(len(self.obs))}
            r = self._agent(self.history, ov)
            return r, r["action"], [r]
        if m == "onpolicy" or (m == "itr" and self.cfg.get("cf_rate", 0) > 0 and self.rng.random() < self.cfg["cf_rate"]):
            if cur.get("view") in ("raw",) or cur.get("view") is None:
                r = self._agent(self.history)
                return r, r["action"], [r]
            exec_view = self.view[oid]
            other = "card" if exec_view == "card+full" else "card+full"
            rE = self._agent(self.history, {oid: exec_view}, role="exec")
            rO = self._agent(self.history, {oid: other}, role="cf", aux=True)
            rR, rS = (rE, rO) if exec_view == "card+full" else (rO, rE)
            cur["a_R"], cur["a_S"] = rR["action"], rS["action"]
            cur["canon_R"] = canon(self.env_name, rR["action"], self.admissible)
            cur["canon_S"] = canon(self.env_name, rS["action"], self.admissible)
            cur["label"] = int(cur["canon_R"] != cur["canon_S"])
            cur["counterfactual"] = True
            return rE, rE["action"], [rE, rO]
        r = self._agent(self.history)
        return r, r["action"], [r]

    def _s1_action(self, hist):
        o = self.obs[-1]
        cands = self._s1_candidates(o["text"], len(hist) == 0)
        if self.env_name == "webshop" and len(hist) == 0:
            return f"search[{self.goal}]", dict(role="s1", action=f"search[{self.goal}]", candidates=1)
        state = (f"Goal: {self.goal}\nRecent actions: {'; '.join(hist[-3:]) or 'none'}\nObservation:\n{o['text']}")
        q = dict(id="ACT", qid="ACT", type="choice", text="Which action should be taken next to accomplish the goal?", options=cands, label="act")
        if len(cands) < 2:
            a = cands[0] if cands else "look"
            return a, dict(role="s1", action=a, candidates=len(cands))
        rd = self.rt.readers[self.cfg["reader"]]
        with self.timer("reader"):
            ans, meta = rd.answer(state, [q])
        self.tot["reader_tokens"] += meta.get("tokens", 0); self.tot["reader_calls"] += 1
        p = ans[0]["probs"]
        j = max(range(len(p)), key=p.__getitem__)
        return cands[j], dict(role="s1", action=cands[j], p=p[j], candidates=len(cands), reader_tokens=meta.get("tokens"))

    def _s1_candidates(self, obs, first):
        adm = list(self.admissible)
        if self.env_name == "alfworld":
            ents = set(w for e in self.entities for w in content_words(e)) | set(content_words(obs))
            if len(adm) > 20:
                adm.sort(key=lambda a: (-len(set(content_words(a)) & ents), a))
            return adm[:20]
        if self.env_name == "scienceworld":
            ew = set(w for e in self.entities for w in content_words(e))
            ow = set(content_words(obs))
            keep = [a for a in adm if (set(content_words(a)) & (ew | ow))]
            keep = sorted(set(keep))
            if not keep:
                keep = sorted(set(adm))
            return keep[:20]
        if self.env_name == "webshop":
            return [a for a in adm if not a.startswith("search[")][:20]
        return adm[:20]

    def _finish_obs_record(self, rec, sr, facts, t):
        rec["t"] = t
        rec["facts"] = facts
        qs = self.obs[rec["obs_id"]].get("qs")
        if qs:
            sres = sr or {"invalid": False, "success": False}
            st = self._state_for_questions()
            rec["truths"] = [ground_truth(self.env_name, q, rec["obs_text"], sres, facts, self.goal, st) if q["checkable"] else None for q in qs]
        self.steps.append(rec)

    def _close_record(self, rec):
        rec["timings"] = dict(self.timer.t)
        rec["wall_end"] = time.perf_counter() - self.t_start
