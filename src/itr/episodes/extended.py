from itr.episodes.base import READ_RE
from itr.episodes.cards import CardEpisode
from itr.repair import ladder as RP
from itr.prompts import extended as PV
from itr.repair import extended as RV
from itr.cards.extended import ExtendedGate
from itr.benchmarks import registry as PRG

EXTENDED_ENVS = PRG.NAMES


class ExtendedEpisode(CardEpisode):
    def __init__(self, env, env_name, ep_id, cfg, rt, seed):
        super().__init__(env, env_name, ep_id, cfg, rt, seed)
        if env_name in EXTENDED_ENVS:
            if PRG.is_pilot(env_name):
                from itr.prompts import base as P0
                P0.ACTION_GRAMMAR.setdefault(env_name, PRG.mod(env_name).GRAMMAR)
            if not getattr(rt, "_extended_exemplars", False):
                orig = rt.exemplars

                def exemplars(name, task_type, eid, _orig=orig):
                    if PRG.is_pilot(name):
                        return PRG.mod(name).EXEMPLARS
                    return PV.EXEMPLARS[name] if name in PV.EXEMPLARS else _orig(name, task_type, eid)
                rt.exemplars = exemplars
                rt._extended_exemplars = True
            if self.gate is not None:
                self.gate = ExtendedGate(self)
            elif self.obs_mode in ("never", "llm_read"):
                self.gate = ExtendedGate(self)

    def _reader(self):
        if self.cfg.get("reader") == "self":
            from itr.cards.self_reader import SelfReaderClient
            return SelfReaderClient(self)
        return self.rt.readers[self.cfg["reader"]]

    def _repair(self, act, reply, cur):
        if self.env_name not in EXTENDED_ENVS:
            return super()._repair(act, reply, cur)
        if not self.repair_mode or READ_RE.match(act or ""):
            return act, None
        if RV.valid(self.env_name, act, self.env):
            return act, None
        self.tot["itr_invalid_proposed"] += 1
        thought = (reply or {}).get("thought", "")
        rep = dict(proposed=act, fail_streak=self.fail_streak)
        x = RV.r1(self.env_name, act, self.env)
        if x:
            self.tot["itr_rep_R1"] += 1
            rep.update(rung="R1", executed=x)
            return x, rep
        cands = [c for c in RV.candidates(self.env_name, act, self.env) if not RV.is_terminal_extended(self.env_name, c)]
        probs, err = None, None
        if cands:
            q = RP.r2_question(cands)
            try:
                with self.timer("reader"):
                    ans, meta = self._reader().answer(RP.r2_state(self.goal, thought, act, cur.get("obs_text") or ""), [q])
                probs = ans[0]["probs"]
                self.tot["itr_repair_reader_calls"] += 1; self.tot["itr_repair_reader_tokens"] += meta.get("tokens", 0)
                self.tot["reader_calls"] += 1; self.tot["reader_tokens"] += meta.get("tokens", 0)
            except Exception as e:
                err = f"{type(e).__name__}: {e}"
                self.tot["itr_repair_reader_errors"] += 1
        opts = cands + [RP.NONE_OPTION]
        rep.update(shortlist=cands, probs=probs, reader_error=err)
        if probs:
            j = max(range(len(probs)), key=probs.__getitem__)
            rep.update(top=opts[j], p_top=probs[j])
            if opts[j] != RP.NONE_OPTION and probs[j] >= self.tau_r and not RV.is_terminal_extended(self.env_name, opts[j]):
                self.tot["itr_rep_R2"] += 1
                rep.update(rung="R2", executed=opts[j])
                return opts[j], rep
        lst = PRG.mod(self.env_name).SIGNATURES if PRG.is_pilot(self.env_name) else RV.SIGNATURES[self.env_name]
        cols = getattr(self.env, "columns", None)
        if self.env_name == "toolqa" and cols:
            lst = lst + [f"columns: {', '.join(cols[:40])}"]
        if self.fail_streak >= 1:
            self.tot["itr_rep_R4"] += 1
            rep.update(rung="R4", executed=act, list=lst)
        else:
            self.tot["itr_rep_R3"] += 1
            rep.update(rung="R3", executed=act, list=lst[:8])
        return act, rep


def episode_class_extended(name):
    if name == "extended":
        return ExtendedEpisode
    raise KeyError(name)
