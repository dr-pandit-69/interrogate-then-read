import os, re, threading, time
from itr.benchmarks.base import BaseEnv, StepResult

os.environ.setdefault("JAVA_TOOL_OPTIONS", "-Xmx1536m -XX:+UseSerialGC")
STAGE_WORDS = ["egg", "larva", "caterpillar", "pupa", "cocoon", "adult", "seed", "seedling", "juvenile", "hatchling",
               "tadpole", "froglet", "nymph", "reproducing stage", "adult stage", "dead", "baby", "young"]


class EnvTimeout(Exception):
    pass


def _call(fn, timeout, *a):
    box = {}

    def run():
        try:
            box["r"] = fn(*a)
        except Exception as e:
            box["e"] = e
    th = threading.Thread(target=run, daemon=True)
    th.start(); th.join(timeout)
    if th.is_alive():
        raise EnvTimeout(f"{getattr(fn, '__name__', fn)} exceeded {timeout}s")
    if "e" in box:
        raise box["e"]
    return box["r"]


class ScienceWorldEnv(BaseEnv):
    name = "scienceworld"
    step_limit = 60
    STEP_TIMEOUT = 60

    def __init__(self):
        self.env = None

    def _ensure(self):
        if self.env is None:
            from scienceworld import ScienceWorldEnv as SW
            self.env = _call(lambda: SW("", envStepLimit=100000), 120)

    def reset(self, episode_id):
        task, var = episode_id.split("::")
        self._ensure()
        _call(self.env.load, self.STEP_TIMEOUT, task, int(var), "easy", False)
        _call(self.env.reset, self.STEP_TIMEOUT)
        self.task, self.var = task, int(var)
        goal = self.env.get_task_description().strip()
        obs0 = _call(self.env.look, self.STEP_TIMEOUT).strip()
        self.score = 0
        self.valid = self.env.get_valid_action_object_combinations()
        self.simplifications = self.env.get_simplifications_used()
        self.done = False
        return dict(goal=goal, obs=obs0, task_type=task, simplifications=self.simplifications)

    def step(self, action):
        obs, reward, done, info = _call(self.env.step, self.STEP_TIMEOUT, action)
        amb = False
        if obs.startswith("Ambiguous request"):
            amb = True
            obs, reward, done, info = _call(self.env.step, self.STEP_TIMEOUT, "0")
        self.score = info["score"]
        self.valid = info.get("valid") or self.valid
        invalid = obs.strip().startswith("No known action matches that input")
        success = self.score >= 100
        self.done = bool(done) or success or self.score < 0
        return StepResult(obs=obs.strip(), reward=float(reward), done=self.done, score=float(self.score), success=success,
                          invalid=invalid, info={"ambiguity_resolved": amb, "moves": info.get("moves")})

    def admissible_actions(self):
        return list(self.valid)

    def _tree(self):
        try:
            return _call(self.env.getObjectTree, self.STEP_TIMEOUT)
        except Exception:
            return None

    def ground_truth_facts(self):
        t = self._tree()
        if t is None:
            return {}
        room, inv = None, []
        rooms = {c["name"]: c for c in (t.get("contents") or {}).values()}
        for rn, r in rooms.items():
            for c in (r.get("contents") or {}).values():
                if c["name"] == "agent":
                    room = rn
                    inv = [x["name"] for x in (c.get("contents") or {}).values()]
        objs, opened, closed, active, inactive, states, stages = [], [], [], [], [], {}, {}

        def walk(n, depth):
            for c in (n.get("contents") or {}).values():
                nm = c["name"]
                objs.append(nm)
                pc = c.get("propContainer") or {}
                if pc.get("isClosable"):
                    (opened if pc.get("isOpen") else closed).append(nm)
                pdv = c.get("propDevice") or {}
                if pdv.get("isActivable"):
                    (active if pdv.get("isActivated") else inactive).append(nm)
                pm = c.get("propMaterial") or {}
                if pm.get("stateOfMatter"):
                    states[nm] = pm["stateOfMatter"]
                if c.get("propLife"):
                    st = [w for w in STAGE_WORDS if w in nm]
                    stages[nm] = st[0] if st else None
                if depth < 4:
                    walk(c, depth + 1)
        if room in rooms:
            walk(rooms[room], 0)
        agent = None
        for c in (rooms.get(room, {}).get("contents") or {}).values():
            if c["name"] == "agent":
                agent = c
        if agent is not None:
            walk(agent, 0)
        portals = [o for o in objs if o.startswith("door") or "door to" in o]
        return dict(room=room, objects=sorted(set(objs)), inventory=inv, opened=opened, closed=closed, active=active,
                    inactive=inactive, states=states, stages=stages, doors=portals, score=self.score)

    def action_type(self, action):
        a = action.strip().lower()
        for k in ("look around", "look at", "look in", "read", "open", "close", "activate", "deactivate", "connect", "disconnect",
                  "use", "go to", "teleport to", "pick up", "put down", "move", "pour", "dunk", "mix", "eat", "flush", "focus on",
                  "wait", "inventory", "task"):
            if a.startswith(k):
                return k.replace(" ", "_")
        return "other"

    def close(self):
        if self.env is not None:
            try:
                self.env.close()
            except Exception:
                pass
            self.env = None

    def kill(self):
        try:
            self.env._gateway.java_process.kill()
        except Exception:
            pass
        self.env = None
