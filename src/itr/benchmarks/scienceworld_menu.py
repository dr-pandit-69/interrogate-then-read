from itr.benchmarks.base import StepResult
from itr.benchmarks.scienceworld import ScienceWorldEnv, _call


class ScienceWorldMenuEnv(ScienceWorldEnv):
    def __init__(self):
        super().__init__()
        self.resolver = None

    def step(self, action):
        obs, reward, done, info = _call(self.env.step, self.STEP_TIMEOUT, action)
        amb, choice, meta, menu = False, None, None, None
        if obs.startswith("Ambiguous request"):
            amb, menu, idx = True, obs, 0
            if self.resolver is not None:
                try:
                    idx, meta = self.resolver(obs, action)
                except Exception as e:
                    idx, meta = 0, {"error": f"{type(e).__name__}: {e}"}
            choice = int(idx)
            obs, reward, done, info = _call(self.env.step, self.STEP_TIMEOUT, str(choice))
        self.score = info["score"]
        self.valid = info.get("valid") or self.valid
        invalid = obs.strip().startswith("No known action matches that input")
        success = self.score >= 100
        self.done = bool(done) or success or self.score < 0
        return StepResult(obs=obs.strip(), reward=float(reward), done=self.done, score=float(self.score), success=success,
                          invalid=invalid, info={"ambiguity_resolved": amb, "moves": info.get("moves"), "menu_choice": choice,
                                                 "menu_meta": meta, "menu_text": menu[:2000] if menu else None})
