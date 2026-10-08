import argparse, glob, gzip, json, os, platform, random, re, socket, sys, threading, time, traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from itr.common import ITR, RUNS, atomic_write_json, read_json, utcnow, sha256_file, sha256_str
from itr.episodes.base import Episode
from itr.runtime import Runtime

JOBS = os.path.join(ITR, "jobs")
FROZEN = os.path.join(ITR, "configs", "frozen")


def safe(ep_id):
    return re.sub(r"[^A-Za-z0-9_.:-]", "_", ep_id).replace("/", "__").replace(":", "~")


def make_env(name):
    if name == "scienceworld":
        from itr.benchmarks.scienceworld import ScienceWorldEnv
        return ScienceWorldEnv()
    if name == "webshop":
        from itr.benchmarks.webshop import WebShopEnv
        return WebShopEnv(url=os.environ.get("WEBSHOP_URL"))
    raise KeyError(name)


def code_hash():
    import hashlib
    h = hashlib.sha256()
    for p in sorted(glob.glob(os.path.join(ITR, "src", "**", "*.py"), recursive=True)):
        h.update(open(p, "rb").read())
    return h.hexdigest()[:16]


def frozen_hashes():
    out = {}
    for p in sorted(glob.glob(os.path.join(FROZEN, "*"))):
        out[os.path.basename(p)] = sha256_file(p)[:16]
    return out


class JobRunner:
    def __init__(self, job, threads):
        self.job = job
        self.threads = int(job.get("threads") or threads)
        self.run_dir = os.path.join(RUNS, job["run_id"])
        os.makedirs(os.path.join(self.run_dir, "eps"), exist_ok=True)
        os.makedirs(os.path.join(self.run_dir, "failed"), exist_ok=True)
        if job.get("webshop_url"):
            os.environ["WEBSHOP_URL"] = job["webshop_url"]
        self.rt = Runtime(job["servers"], job["cfg"])
        self.local = threading.local()
        self.done_lock = threading.Lock()
        self.n_done = 0
        self.t0 = time.time()

    def env(self):
        if not hasattr(self.local, "env") or self.local.env is None:
            self.local.env = make_env(self.job["benchmark"])
        return self.local.env

    def run_one(self, ep_id):
        out = os.path.join(self.run_dir, "eps", safe(ep_id) + ".json.gz")
        if os.path.exists(out):
            return "skip"
        last = None
        for attempt in range(2):
            try:
                env = self.env()
                ep, steps = Episode(env, self.job["benchmark"], ep_id, self.job["cfg"], self.rt, self.job["seed"]).run()
                ep["attempt"] = attempt
                atomic_write_json(out, {"episode": ep, "steps": steps}, gz=True)
                with self.done_lock:
                    self.n_done += 1
                return "ok"
            except Exception as e:
                last = traceback.format_exc()
                try:
                    e_ = self.local.env
                    if hasattr(e_, "kill"):
                        e_.kill()
                    else:
                        e_.close()
                except Exception:
                    pass
                self.local.env = None
        atomic_write_json(os.path.join(self.run_dir, "failed", safe(ep_id) + ".json"),
                          {"episode_id": ep_id, "error": last[-4000:], "time": utcnow()})
        return "failed"

    def write_manifest(self, status):
        j = self.job
        man = dict(run_id=j["run_id"], job_id=j.get("job_id"), benchmark=j["benchmark"], split=j["split"], method=j["cfg"]["method"],
                   seed=j["seed"], cfg=j["cfg"], servers=j["servers"], n_episodes=len(j["episodes"]), code_hash=code_hash(),
                   frozen=frozen_hashes(), models=json.load(open(os.path.join(ITR, "results/model_revisions.json"))),
                   host=socket.gethostname(), slurm_job=os.environ.get("SLURM_JOB_ID"), gpu=j.get("gpu"),
                   started=j.get("started"), finished=utcnow() if status == "done" else None, status=status,
                   python=platform.python_version())
        try:
            import importlib.metadata as md
            man["vllm_version"] = "0.31.0+cu129"
        except Exception:
            pass
        atomic_write_json(os.path.join(self.run_dir, "manifest.json"), man)

    def heartbeat(self, stop):
        while not stop.is_set():
            hb = dict(time=utcnow(), pid=os.getpid(), host=socket.gethostname(), run_id=self.job["run_id"], done=self.n_done,
                      total=len(self.job["episodes"]), elapsed_s=round(time.time() - self.t0))
            atomic_write_json(os.path.join(self.run_dir, "heartbeat.json"), hb)
            stop.wait(60)

    def run(self):
        self.job["started"] = self.job.get("started") or utcnow()
        self.write_manifest("running")
        stop = threading.Event()
        th = threading.Thread(target=self.heartbeat, args=(stop,), daemon=True); th.start()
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
        return status, res


def finalize(run_dir):
    files = sorted(glob.glob(os.path.join(run_dir, "eps", "*.json.gz")))
    eps_tmp = os.path.join(run_dir, ".episodes.jsonl.tmp")
    st_tmp = os.path.join(run_dir, ".steps.jsonl.gz.tmp")
    with open(eps_tmp, "w") as fe, gzip.open(st_tmp, "wt") as fs:
        for p in files:
            d = read_json(p)
            fe.write(json.dumps(d["episode"]) + "\n")
            for s in d["steps"]:
                s = dict(s, episode_id=d["episode"]["episode_id"])
                fs.write(json.dumps(s) + "\n")
    os.replace(eps_tmp, os.path.join(run_dir, "episodes.jsonl"))
    os.replace(st_tmp, os.path.join(run_dir, "steps.jsonl.gz"))


MEM_PER_THREAD_GB = {"scienceworld": 0.62, "alfworld": 0.17, "webshop": 0.03}
MEM_WORKER_GB, MEM_FRACTION, MEM_RAMP_S = 0.35, 0.88, 180
_skip_logged = {}


def _cgroup_dir():
    jid = os.environ.get("SLURM_JOB_ID")
    return f"/sys/fs/cgroup/system.slice/slurmstepd.scope/job_{jid}" if jid else None


def alloc_mem():
    d = _cgroup_dir()
    try:
        anon = next(int(ln.split()[1]) for ln in open(os.path.join(d, "memory.stat")) if ln.startswith("anon "))
        lim = int(open(os.path.join(d, "memory.max")).read().strip())
        return anon / 2 ** 30, lim / 2 ** 30
    except Exception:
        return None


def job_need_gb(j, threads_default=8):
    return MEM_WORKER_GB + MEM_PER_THREAD_GB.get(j.get("benchmark"), 0.3) * int(j.get("threads") or threads_default)


def ramping_gb(jid):
    tot = 0.0
    for p in glob.glob(os.path.join(JOBS, "running", "*.json")):
        try:
            j = json.load(open(p))
        except Exception:
            continue
        if j.get("alloc") == jid and time.time() - j.get("claimed_t", 0) < MEM_RAMP_S:
            tot += job_need_gb(j)
    return tot


def max_jobs(gpu):
    p = os.path.join(ITR, "run", f"max_jobs_{gpu}")
    try:
        return int(open(p).read().strip())
    except Exception:
        return None


def claim(gpu):
    cap = max_jobs(gpu)
    if cap is not None:
        n_run = 0
        for p in glob.glob(os.path.join(JOBS, "running", "*.json")):
            try:
                n_run += json.load(open(p)).get("gpu") == gpu
            except Exception:
                pass
        if n_run >= cap:
            return None
        try:
            reg = open(os.path.join(ITR, "run", "regime")).read().split()
            if reg[0] == "BUSY" and time.time() - float(reg[3]) < 300 and n_run >= 3:
                return None
        except Exception:
            pass
    mem = alloc_mem()
    jid = os.environ.get("SLURM_JOB_ID")
    ramp = ramping_gb(jid) if mem else 0.0
    for p in sorted(glob.glob(os.path.join(JOBS, "pending", "*.json"))):
        try:
            j = json.load(open(p))
        except Exception:
            continue
        if j.get("gpu", "any") not in (gpu, "any"):
            continue
        if mem and mem[0] + ramp + job_need_gb(j) > MEM_FRACTION * mem[1]:
            if time.time() - _skip_logged.get(j["job_id"], 0) > 600:
                _skip_logged[j["job_id"]] = time.time()
                print(f"{utcnow()} defer {j['job_id']}: allocation {jid} anon {mem[0]:.1f} + ramping {ramp:.1f} + need "
                      f"{job_need_gb(j):.1f} GiB > {MEM_FRACTION:.0%} of {mem[1]:.1f} GiB", flush=True)
            continue
        dst = os.path.join(JOBS, "running", os.path.basename(p))
        try:
            os.rename(p, dst)
        except OSError:
            continue
        j["alloc"], j["claimed_t"] = jid, time.time()
        try:
            with open(dst + ".tmp", "w") as f:
                json.dump(j, f, indent=1)
            os.replace(dst + ".tmp", dst)
        except OSError:
            pass
        j["_path"] = dst
        return j
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", required=True)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--job", help="run this job file directly (no queue)")
    a = ap.parse_args()
    boot_hash = code_hash()
    while True:
        if not a.job and code_hash() != boot_hash:
            print(f"{utcnow()} source code changed since start ({boot_hash}); exiting so the launcher restarts with fresh code", flush=True)
            return
        if a.job:
            j = json.load(open(a.job)); j["_path"] = None
        else:
            j = claim(a.gpu)
        if j is None:
            if a.once:
                return
            time.sleep(20)
            continue
        print(f"{utcnow()} worker pid={os.getpid()} gpu={a.gpu} starting {j['run_id']} ({len(j['episodes'])} eps)", flush=True)
        try:
            status, res = JobRunner(j, a.threads).run()
            dst = "done" if status == "done" else "failed"
        except Exception:
            traceback.print_exc()
            dst, res = "failed", {}
        print(f"{utcnow()} finished {j['run_id']} -> {dst} {res}", flush=True)
        if j.get("_path"):
            jj = {k: v for k, v in j.items() if k != "_path"}
            jj["result"] = res; jj["finished"] = utcnow()
            atomic_write_json(os.path.join(JOBS, dst, os.path.basename(j["_path"])), jj)
            os.remove(j["_path"])
        if a.once or a.job:
            return


if __name__ == "__main__":
    main()
