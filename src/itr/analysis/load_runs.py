import glob, gzip, json, os, re
import numpy as np
from itr.common import ITR, content_words

RUNS_BASE = os.path.join(ITR, "runs/base")

ERROR_RE = {
    "alfworld": re.compile(r"^\s*nothing happens\.?\s*$", re.I),
    "scienceworld": re.compile(r"^\s*(no known action matches|that can'?t be|i'?m not sure|it'?s not clear how|unknown action|"
                               r"nothing happens|you can'?t|the [\w ]+ (isn'?t|is not) open|there is nothing|you do not see)", re.I),
    "webshop": re.compile(r"invalid action", re.I),
}


def load_run(run_id, steps=True):
    rd = os.path.join(RUNS_BASE, run_id)
    eps, st = [], []
    for p in sorted(glob.glob(os.path.join(rd, "eps", "*.json.gz"))):
        d = json.load(gzip.open(p))
        eps.append(d["episode"])
        if steps:
            for s in d["steps"]:
                s["episode_id"] = d["episode"]["episode_id"]
                st.append(s)
    return eps, st


def by_episode(steps):
    out = {}
    for s in steps:
        out.setdefault(s["episode_id"], []).append(s)
    for k in out:
        out[k].sort(key=lambda s: (s.get("t", 10 ** 6), s.get("obs_id", 10 ** 6)))
    return out


def ratio_ci(num, den, B=2000, seed=0):
    num, den = np.asarray(num, float), np.asarray(den, float)
    if len(num) == 0 or den.sum() == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(num), size=(B, len(num)))
    bs = num[idx].sum(1) / np.maximum(den[idx].sum(1), 1e-12)
    return float(num.sum() / den.sum()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def mean_ci(x, B=2000, seed=0):
    x = np.asarray(x, float)
    if len(x) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    bs = x[rng.integers(0, len(x), size=(B, len(x)))].mean(1)
    return float(x.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def is_error_obs(bench, text, prev_invalid=False):
    return bool(prev_invalid) or bool(ERROR_RE[bench].search(text or ""))


def mentions(entity, text):
    ew = content_words(entity)
    tw = set(content_words(text))
    return bool(ew) and all(w in tw for w in ew)


def append_notes(report_path):
    name = os.path.basename(report_path).replace(".md", ".notes.md")
    p = os.path.join(ITR, "reports/base", "notes", name)
    if os.path.exists(p):
        with open(report_path, "a") as f:
            f.write("\n" + open(p).read())
