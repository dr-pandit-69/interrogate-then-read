import argparse, gzip, json, os, re, sys
from concurrent.futures import ThreadPoolExecutor
from itr.analysis.load import load_run
from itr.canonical import canon, norm, _alf_syn, _sci_syn
from itr.common import RESULTS, atomic_write_bytes
from itr.episodes.base import obs_hash, READ_RE
from itr.run.worker import make_env


def adm_set(env_name, env):
    if env_name == "webshop":
        st = env.state
        if st.get("page_type") == "init":
            return None
        return {canon("webshop", a) for a in env.admissible_actions()}
    adm = env.admissible_actions()
    f = _alf_syn if env_name == "alfworld" else _sci_syn
    return {f(norm(a)) for a in adm}


def valid(env_name, action, adm, page):
    a = (action or "").strip()
    if READ_RE.match(a):
        return True
    if env_name in ("fever", "toolqa", "hotpotqa", "kgqa", "medagent", "sweloc"):
        from itr.repair.extended import valid as ext_valid
        return ext_valid(env_name, a)
    c = canon(env_name, a)
    if env_name == "webshop":
        if adm is None:
            return a.startswith("search[") and a.endswith("]")
        return c in adm or (c == "click:< prev" and page in ("item", "item_sub"))
    return c in adm


def replay_episode(env_name, ep, steps, env):
    out = []
    r0 = env.reset(ep["episode_id"])
    obs = [s for s in steps if "obs_id" in s]
    for i, s in enumerate(obs):
        if i > 0:
            pass
        adm = adm_set(env_name, env)
        page = env.state.get("page_type") if env_name == "webshop" else None
        rec = dict(episode_id=ep["episode_id"], obs_id=s["obs_id"])
        if "a_S" in s:
            rec["valid_S"] = valid(env_name, s["a_S"], adm, page)
            rec["valid_R"] = valid(env_name, s["a_R"], adm, page)
        rec["obs_match"] = (obs_hash(s.get("obs_text")) == s.get("obs_hash"))
        out.append(rec)
        act = s.get("action")
        if act is None:
            break
        sr = env.step(act)
        if sr["done"]:
            break
        if i + 1 < len(obs) and obs_hash(sr["obs"]) != obs[i + 1].get("obs_hash"):
            rec["next_obs_mismatch"] = True
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--runs", nargs="+", required=True); ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    os.makedirs(os.path.join(RESULTS, "validity"), exist_ok=True)
    for run in a.runs:
        out = os.path.join(RESULTS, "validity", run + ".jsonl.gz")
        if os.path.exists(out):
            continue
        env_name = run.split("_")[0]
        eps, st = load_run(run)
        by = {}
        for s in st:
            by.setdefault(s["episode_id"], []).append(s)
        import threading
        local = threading.local()

        def one(ep):
            if not hasattr(local, "env"):
                local.env = make_env(env_name)
            try:
                return replay_episode(env_name, ep, sorted(by[ep["episode_id"]], key=lambda x: x.get("obs_id", 10**9)), local.env)
            except Exception as e:
                return [dict(episode_id=ep["episode_id"], error=f"{type(e).__name__}: {e}")]
        with ThreadPoolExecutor(a.threads) as ex:
            recs = [r for rr in ex.map(one, eps) for r in rr]
        atomic_write_bytes(out, gzip.compress(("\n".join(json.dumps(r) for r in recs) + "\n").encode()))
        n = sum(1 for r in recs if "valid_S" in r)
        print(run, "decision steps", n, "valid_S", sum(r.get("valid_S", False) for r in recs) / max(n, 1),
              "obs_match", sum(r.get("obs_match", False) for r in recs) / max(len(recs), 1), flush=True)


if __name__ == "__main__":
    main()
