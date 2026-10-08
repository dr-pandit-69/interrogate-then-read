import argparse, json, os, time
from itr.common import ITR
from itr.run.runner import JobRunner

QUEUES = ("configs/main/queue.json", "configs/extended/queue.json")


def find_row(run_id, queue=None):
    for q in ([queue] if queue else QUEUES):
        for e in json.load(open(os.path.join(ITR, q))):
            if e["run_id"] == run_id:
                return e
    raise SystemExit(f"{run_id}: not in {queue or ' / '.join(QUEUES)}")


def episodes_of(row):
    if row.get("episodes"):
        return list(row["episodes"])
    if row.get("episodes_key"):
        return json.load(open(os.path.join(ITR, "configs/main/episodes.json")))[row["bench"]][row["episodes_key"]]
    return json.load(open(os.path.join(ITR, row["split_file"])))[row["split"]]


def make_job(row, servers, webshop_url, threads=None, limit=0):
    extended = row.get("cls") == "extended"
    cfg = dict(method="full", reader="decider-2b", tag="extended" if extended else "main", benchmark=row["bench"])
    cfg.update(row["cfg"])
    eps = episodes_of(row)
    return dict(job_id=row["run_id"], run_id=row["run_id"], benchmark=row["bench"], split=row.get("split"), seed=row.get("seed", 0),
                episodes=eps[:limit] if limit else eps, cfg=cfg, servers=servers, episode_class=row.get("cls", "full"),
                threads=threads or row.get("threads", 8), runs_root="runs/extended" if extended else "runs/main",
                webshop_url=webshop_url, env_mode=row.get("env_mode"), created=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))


def main():
    ap = argparse.ArgumentParser(description="Run one row of the experiment queues.")
    ap.add_argument("run_id")
    ap.add_argument("--queue", default=None)
    ap.add_argument("--agent", default="http://localhost:28000")
    ap.add_argument("--reader", action="append", default=[], help="NAME=URL (default decider-2b=http://localhost:28100)")
    ap.add_argument("--summarizer", default="http://localhost:28002")
    ap.add_argument("--webshop", default="http://localhost:28300")
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--limit", type=int, default=0, help="run only the first N episodes")
    ap.add_argument("--dry", action="store_true", help="print the job and exit")
    a = ap.parse_args()
    readers = dict(r.split("=", 1) for r in a.reader) or {"decider-2b": "http://localhost:28100"}
    job = make_job(find_row(a.run_id, a.queue), dict(agent=a.agent, readers=readers, summarizer=a.summarizer), a.webshop, a.threads, a.limit)
    if a.dry:
        print(json.dumps(dict(job, episodes=f"{len(job['episodes'])} episodes"), indent=1))
        return
    os.makedirs(os.path.join(ITR, "jobs"), exist_ok=True)
    json.dump(job, open(os.path.join(ITR, "jobs", job["run_id"] + ".json"), "w"), indent=1)
    JobRunner(job).run()


if __name__ == "__main__":
    main()
