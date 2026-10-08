import fnmatch, glob, json, os, sys
import numpy as np
from itr.common import ITR
from itr.analysis.compare import load_eps, metrics, run_dir


def summary(run):
    E, _ = load_eps(run)
    rd = run_dir(run)
    n_failed = len(glob.glob(os.path.join(rd, "failed", "*.json"))) if rd else 0
    if not E:
        return dict(run=run, n=0, failed=n_failed)
    M = [metrics(e) for e in E.values()]
    g = lambda k: float(np.mean([m[k] for m in M]))
    s = lambda k: int(sum(m[k] for m in M))
    gated = s("gated")
    return dict(run=run, n=len(M), failed=n_failed, succ=s("success"), acc=100 * g("success"), steps=g("steps"), calls=g("calls"),
                input=g("input"), uncached=g("uncached"), decode=g("decode"), reader_calls=s("reader_calls"), reader_errors=s("reader_errors"),
                reader_tokens=g("reader_tokens"), weighted=g("weighted"), read_rate=(s("read_obs") / gated) if gated else None, gated=gated,
                cards=s("cards"), R1=s("rep_R1"), R2=s("rep_R2"), R3=s("rep_R3"), R4=s("rep_R4"), inv=s("inv_proposed") or s("invalid"),
                timeouts=s("timeout"), drops=s("drops"), wall=g("wall"))


def table(runs):
    rows = ["| run | n | failed | succ | acc % | steps | calls | input | uncached | reader calls (err) | read rate | R1/R2/R3/R4 | invalid | step-limit | wall s |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in runs:
        x = summary(r)
        if not x.get("n"):
            rows.append(f"| {r} | 0 | {x.get('failed', 0)} | | | | | | | | | | | | |")
            continue
        rr = f"{100 * x['read_rate']:.0f}% of {x['gated']}" if x["read_rate"] is not None else "-"
        rows.append(f"| {r} | {x['n']} | {x['failed']} | {x['succ']} | {x['acc']:.1f} | {x['steps']:.1f} | {x['calls']:.1f} | {x['input']:.0f} | "
                    f"{x['uncached']:.0f} | {x['reader_calls']} ({x['reader_errors']}) | {rr} | {x['R1']}/{x['R2']}/{x['R3']}/{x['R4']} | {x['inv']} | "
                    f"{x['timeouts']} | {x['wall']:.0f} |")
    return "\n".join(rows)


def expand(pats):
    names = sorted(os.listdir(os.path.join(ITR, "runs/extended")))
    out = []
    for p in pats:
        out += [n for n in names if fnmatch.fnmatch(n, p)] if any(c in p for c in "*?[") else [p]
    return out


if __name__ == "__main__":
    print(table(expand(sys.argv[1:])))
