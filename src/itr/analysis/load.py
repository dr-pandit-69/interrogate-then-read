import glob, gzip, json, os
from itr.common import RUNS


def load_run(run_id, steps=True):
    rd = os.path.join(RUNS, run_id)
    eps, st = [], []
    for p in sorted(glob.glob(os.path.join(rd, "eps", "*.json.gz"))):
        d = json.load(gzip.open(p))
        eps.append(d["episode"])
        if steps:
            for s in d["steps"]:
                s["episode_id"] = d["episode"]["episode_id"]
                st.append(s)
    return eps, st


def runs_matching(pattern):
    return sorted(os.path.basename(p) for p in glob.glob(os.path.join(RUNS, pattern)))


def decision_steps(steps):
    return [s for s in steps if "label" in s and "features" in s]
