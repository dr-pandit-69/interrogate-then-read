import json, os, random, socket, sys, threading, time, traceback, platform
from concurrent.futures import ThreadPoolExecutor, as_completed
from itr.common import ITR, atomic_write_json, utcnow
from itr.runtime import Runtime
from itr.run.worker import make_env, code_hash, frozen_hashes, finalize, safe

RUNS_BASE = os.path.join(ITR, "runs/base")


def episode_class(name):
    if name == "plan_probe":
        from itr.episodes.plan_probe import PlanProbeEpisode
        return PlanProbeEpisode
    if name == "itr2":
        from itr.episodes.closed_loop import ClosedLoopEpisode
        return ClosedLoopEpisode
    if name == "full":
        from itr.episodes.base import Episode
        return Episode
    if name == "extended":
        from itr.episodes.extended import episode_class_extended
        return episode_class_extended(name)
    if name == "cards":
        from itr.episodes.cards import episode_class_cards
        return episode_class_cards(name)
    raise KeyError(name)


class JobRunner:
    def __init__(self, job):
        self.job = job
        self.threads = int(job.get("threads") or 8)
        self.run_dir = os.path.join(ITR, job.get("runs_root", "runs/base"), job["run_id"])
        os.makedirs(os.path.join(self.run_dir, "eps"), exist_ok=True)
        os.makedirs(os.path.join(self.run_dir, "failed"), exist_ok=True)
        if job.get("webshop_url"):
            os.environ["WEBSHOP_URL"] = job["webshop_url"]
        self.rt = Runtime(job["servers"], job["cfg"])
        self.cls = episode_class(job["episode_class"])
        self.local = threading.local()
        self.lock = threading.Lock()
        self.n_done = 0
        self.t0 = time.time()
        self.code_hash0 = code_hash()
        try:
            import tarfile
            snap = os.path.join(self.run_dir, f"code_snapshot_{self.code_hash0}.tar.gz")
            if not os.path.exists(snap):
                with tarfile.open(snap, "w:gz") as tf:
                    tf.add(os.path.join(ITR, "src", "itr"), arcname="itr", filter=lambda ti: None if "__pycache__" in ti.name else ti)
        except Exception:
            pass

    def env(self):
        if getattr(self.local, "env", None) is None:
            if self.job.get("env_mode") == "html":
                from itr.benchmarks.webshop_html import WebShopHTMLEnv
                self.local.env = WebShopHTMLEnv(url=os.environ.get("WEBSHOP_URL"))
            elif self.job.get("env_mode") == "sciw_menu":
                from itr.benchmarks.scienceworld_menu import ScienceWorldMenuEnv
                self.local.env = ScienceWorldMenuEnv()
            elif self.job.get("benchmark") in ("medagent",):
                from itr.benchmarks import registry as PRG
                self.local.env = PRG.make_env(self.job.get("env_mode") or self.job["benchmark"])
            else:
                self.local.env = make_env(self.job["benchmark"])
        return self.local.env

    def run_one(self, ep_id):
        out = os.path.join(self.run_dir, "eps", safe(ep_id) + ".json.gz")
        if os.path.exists(out):
            return "skip"
        last = None
        for attempt in range(2):
            try:
                ep, steps = self.cls(self.env(), self.job["benchmark"], ep_id, self.job["cfg"], self.rt, self.job["seed"]).run()
                ep["attempt"] = attempt
                atomic_write_json(out, {"episode": ep, "steps": steps}, gz=True)
                with self.lock:
                    self.n_done += 1
                return "ok"
            except Exception:
                last = traceback.format_exc()
                try:
                    e_ = self.local.env
                    e_.kill() if hasattr(e_, "kill") else e_.close()
                except Exception:
                    pass
                self.local.env = None
        atomic_write_json(os.path.join(self.run_dir, "failed", safe(ep_id) + ".json"),
                          {"episode_id": ep_id, "error": last[-4000:], "time": utcnow()})
        return "failed"

    def write_manifest(self, status):
        j = self.job
        man = dict(run_id=j["run_id"], benchmark=j["benchmark"], split=j["split"], episode_class=j["episode_class"], cfg=j["cfg"],
                   env_mode=j.get("env_mode", "text"),
                   seed=j["seed"], servers=j["servers"], n_episodes=len(j["episodes"]), episodes=j["episodes"], code_hash=self.code_hash0,
                   code_hash_at_write=code_hash(),
                   frozen_v1=frozen_hashes(), host=socket.gethostname(), slurm_job=os.environ.get("SLURM_JOB_ID"),
                   started=j.get("started"), finished=utcnow() if status in ("done", "partial") else None, status=status,
                   python=platform.python_version(), vllm_version="0.31.0+cu129")
        atomic_write_json(os.path.join(self.run_dir, "manifest.json"), man)

    def heartbeat(self, stop):
        while not stop.is_set():
            atomic_write_json(os.path.join(self.run_dir, "heartbeat.json"),
                              dict(time=utcnow(), pid=os.getpid(), host=socket.gethostname(), run_id=self.job["run_id"],
                                   done=self.n_done, total=len(self.job["episodes"]), elapsed_s=round(time.time() - self.t0)))
            stop.wait(60)

    def run(self):
        self.job["started"] = self.job.get("started") or utcnow()
        self.write_manifest("running")
        stop = threading.Event()
        threading.Thread(target=self.heartbeat, args=(stop,), daemon=True).start()
        eps = list(self.job["episodes"])
        if not self.job["cfg"].get("ordered"):
            random.Random(self.job["seed"]).shuffle(eps)
        res = {"ok": 0, "skip": 0, "failed": 0}
        with ThreadPoolExecutor(max_workers=self.threads) as ex:
            futs = {ex.submit(self.run_one, e): e for e in eps}
            for f in as_completed(futs):
                res[f.result()] += 1
        stop.set()
        status = "done" if res["failed"] == 0 else "partial"
        finalize(self.run_dir)
        self.write_manifest(status)
        print(f"{utcnow()} finished {self.job['run_id']} -> {status} {res}", flush=True)
        return status, res


if __name__ == "__main__":
    job = json.load(open(sys.argv[1]))
    JobRunner(job).run()
