import functools, json, os, pickle, threading
from concurrent.futures import ThreadPoolExecutor
from itr.prompts import base as P
from itr.agent import AgentClient, ReaderClient, SummarizerClient, post
from itr.common import ITR, DATA, CONFIGS


class RawGateClient:
    def __init__(self, url, benchmark=None):
        self.url = url.rstrip("/") + "/rawgate"
        self.benchmark = benchmark

    def score(self, goal, prev_action, obs):
        r = post(self.url, {"benchmark": self.benchmark, "items": [{"goal": goal, "prev_action": prev_action, "obs": obs}]})
        return r["scores"][0]


class Runtime:
    def __init__(self, servers, cfg):
        self.agent = AgentClient(servers["agent"], stream=cfg.get("stream", False), max_tokens=int(cfg.get("agent_max_tokens") or 128),
                                 merge_system=bool(cfg.get("agent_merge_system")),
                                 no_template_kwargs=bool(cfg.get("agent_no_template_kwargs")))
        self.readers = {n: ReaderClient(u, n) for n, u in (servers.get("readers") or {}).items()}
        self.summarizer = SummarizerClient(servers["summarizer"], model="summarizer") if servers.get("summarizer") else None
        self.rawgate = RawGateClient(servers["rawgate"], cfg.get("benchmark")) if servers.get("rawgate") else None
        self.pool = ThreadPoolExecutor(max_workers=16)
        self.controller = None
        if cfg.get("controller"):
            from itr.gate.model import load_controller
            self.controller = load_controller(cfg["controller"])
        self._sci = None
        self._goals = None
        self._lock = threading.Lock()

    @functools.lru_cache(maxsize=None)
    def _alf_ex(self, task_type):
        return P.alfworld_exemplars(task_type)

    def exemplars(self, env_name, task_type, ep_id):
        if env_name == "alfworld":
            return self._alf_ex(task_type)
        if env_name == "webshop":
            return P.webshop_exemplar()
        if self._sci is None:
            with self._lock:
                if self._sci is None:
                    self._sci = json.load(open(os.path.join(CONFIGS, "sciworld_exemplars.json")))
        return self._sci[ep_id.split("::")[0]]["text"]

    def webshop_goal(self, ep_id):
        if self._goals is None:
            with self._lock:
                if self._goals is None:
                    self._goals = json.load(open(os.path.join(DATA, "webshop/prep/goals_full.json")))
        g = self._goals[int(ep_id.split("_")[-1])]
        return dict(asin=g["asin"], goal_options=g.get("goal_options"), attributes=g.get("attributes"), price_upper=g.get("price_upper"),
                    instruction=g.get("instruction_text"))
