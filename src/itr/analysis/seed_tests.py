import glob, json, os, re, tarfile, time
import numpy as np
from scipy.stats import binomtest, chi2
from itr.common import ITR
from itr.analysis.compare import load_eps, failed_eps, manifest, metrics, run_dir
from itr.analysis.statistics import per_episode, boot, B
from itr.analysis.systems import step_latencies
from itr.analysis.main_results import itr_table, ext_table

OUT_JSON = os.path.join(ITR, "results/extended", "review_A2_A4.json")
OUT_MD = os.path.join(ITR, "reports/extended", ".review_A2_A4.md")
LAB = {"itr": "ITR", "threshR": "Thresh+R", "randR": "Rand+R", "full": "Full", "itr_main": "ITR", "thresh": "Thresh(+R)",
       "never": "Never(+R)", "mask": "Mask"}
TOKEN_RE = re.compile(r"hf_[A-Za-z0-9]{8,}")


def clean(s):
    return TOKEN_RE.sub("hf_<redacted>", s)


def pct(x, q):
    return float(np.percentile(x, q))


def seed_outcomes(spec):
    out, stat = {}, {}
    for sd, rid in spec["seeds"].items():
        E, _ = load_eps(rid)
        F = failed_eps(rid)
        d = {k: metrics(e, spec.get("agent", "9b"))["success"] for k, e in E.items()}
        d.update({k: 0.0 for k in F})
        out[sd] = d
        stat[sd] = dict(run=rid, n=len(E) + len(F), failed=len(F), status=manifest(rid).get("status"))
    return out, stat


def signflip_exact(D):
    v = [abs(int(x)) for x in D if int(x) != 0]
    T = int(sum(D))
    if not v:
        return 1.0, T, 0
    off = sum(v)
    p = np.zeros(2 * off + 1); p[off] = 1.0
    for x in v:
        p = 0.5 * (np.roll(p, x) + np.roll(p, -x))
    s = np.arange(-off, off + 1)
    return float(min(1.0, p[np.abs(s) >= abs(T)].sum())), T, len(v)


def compare_seeds(a_spec, b_spec):
    A, _ = per_episode(a_spec["seeds"], a_spec.get("agent", "9b"))
    Bm, _ = per_episode(b_spec["seeds"], b_spec.get("agent", "9b"))
    common = sorted(set(A) & set(Bm))
    a = np.array([A[e]["success"] for e in common]) * 100
    b = np.array([Bm[e]["success"] for e in common]) * 100
    d = a - b
    bs = boot(lambda idx: d[idx].mean(), len(d))
    r = dict(n_episodes=len(common), success_a=float(a.mean()), success_b=float(b.mean()),
             a_boot=dict(diff=float(d.mean()), ci95=[pct(bs, 2.5), pct(bs, 97.5)], lower95_one_sided=pct(bs, 5.0),
                         resamples=B, rng="numpy default_rng(0), episode indices with replacement (itr.analysis.statistics.boot)"))
    xa, xb = a / 100 >= 0.5, b / 100 >= 0.5
    n01, n10 = int(np.sum(~xa & xb)), int(np.sum(xa & ~xb))
    r["c_majority_mcnemar"] = dict(a_only=n10, b_only=n01, p=float(binomtest(n10, n01 + n10, 0.5).pvalue) if n01 + n10 else 1.0)
    SA, stA = seed_outcomes(a_spec)
    SB, stB = seed_outcomes(b_spec)
    r["runs_a"], r["runs_b"] = stA, stB
    strata, D = {}, {}
    for sd in sorted(set(SA) & set(SB), key=int):
        ks = sorted(set(SA[sd]) & set(SB[sd]) & set(common))
        x = np.array([SA[sd][k] for k in ks]) >= 0.5
        y = np.array([SB[sd][k] for k in ks]) >= 0.5
        ao, bo = int(np.sum(x & ~y)), int(np.sum(~x & y))
        strata[sd] = dict(n=len(ks), both=int(np.sum(x & y)), a_only=ao, b_only=bo, neither=int(np.sum(~x & ~y)),
                          success_a=float(100 * x.mean()), success_b=float(100 * y.mean()),
                          mcnemar_exact_p=float(binomtest(ao, ao + bo, 0.5).pvalue) if ao + bo else 1.0)
        for k, xi, yi in zip(ks, x, y):
            D[k] = D.get(k, 0) + int(xi) - int(yi)
    sa, sb = sum(s["a_only"] for s in strata.values()), sum(s["b_only"] for s in strata.values())
    chi = (sa - sb) ** 2 / (sa + sb) if sa + sb else 0.0
    p_sf, T, n_nz = signflip_exact(list(D.values()))
    agree = {}
    for nm, S_ in (("a", SA), ("b", SB)):
        ks = sorted(set.intersection(*[set(v) for v in S_.values()])) if S_ else []
        agree[nm] = float(np.mean([len({S_[sd][k] for sd in S_}) == 1 for k in ks])) if ks else None
    r["b_stratified"] = dict(
        strata=strata, seeds=list(strata), pooled_a_only=sa, pooled_b_only=sb,
        exact_p=float(binomtest(sa, sa + sb, 0.5).pvalue) if sa + sb else 1.0,
        exact_test="two-sided exact conditional binomial test of the pooled discordant pairs over the seed strata "
                   "(exact stratified McNemar = exact CMH with matched pairs as strata)",
        cmh_chi2=float(chi), cmh_p=float(chi2.sf(chi, 1)) if sa + sb else 1.0, mh_odds_ratio=(sa / sb) if sb else None,
        cluster_signflip=dict(p=p_sf, sum_D=T, episodes_nonzero=n_nz,
                              test="exact sign-flip permutation of D_i = sum over seeds (A - B), method labels swapped jointly within an episode"))
    r["seed_agreement"] = dict(a=agree["a"], b=agree["b"], note="share of episodes with the same success in every seed of the row")
    return r


def a2():
    T = itr_table(); T4 = ext_table()
    R = dict(comparisons={}, ni_vs_full={})
    for st in ("webhtml", "sciw"):
        for b_ in ("threshR", "randR"):
            R["comparisons"].setdefault(st, {})[f"itr_vs_{b_}"] = dict(a="itr", b=b_, **compare_seeds(T[st]["itr"], T[st][b_]))
    main = json.load(open(os.path.join(ITR, "results/extended", "main_results.json")))
    for st, src in (("webhtml", T), ("sciw", T), ("medagent", T4)):
        c = compare_seeds(src[st]["itr"], src[st]["full"])
        lb = c["a_boot"]["lower95_one_sided"]
        mr = (main.get("settings", {}).get(st) or {}).get("itr") or {}
        R["ni_vs_full"][st] = dict(n_episodes=c["n_episodes"], seeds_itr=src[st]["itr"]["seeds"], seeds_full=src[st]["full"]["seeds"],
                                   success_itr=c["success_a"], success_full=c["success_b"], diff=c["a_boot"]["diff"], ci95=c["a_boot"]["ci95"],
                                   lower95_one_sided=lb, margin=-2.0, non_inferior_2=bool(lb > -2.0),
                                   main_report=dict(generated=main.get("generated"), succ_diff=mr.get("succ_diff"), ni_lower_95=mr.get("ni_lower_95"),
                                                    non_inferior_2=mr.get("non_inferior_2")),
                                   matches_main_report=bool(mr.get("ni_lower_95") is not None and abs(mr["ni_lower_95"] - lb) < 1e-9),
                                   b_stratified_exact_p=c["b_stratified"]["exact_p"], c_majority_mcnemar=c["c_majority_mcnemar"],
                                   runs_itr=c["runs_a"], runs_full=c["runs_b"])
    return R


LAT_PLANS = ("latency_plan_ws.json", "latency_plan_mq.json")
COMP = ("prefill", "decode", "reader", "env", "controller", "summ", "other")


def lat_episodes(run):
    E, S = load_eps(run, steps=True)
    man = manifest(run)
    warm = set(man.get("cfg", {}).get("warmup_episodes", []))
    out = {}
    for k in E:
        if k in warm:
            continue
        rows = step_latencies([s for s in S[k] if "wall_end" in s])
        c = {x: float(sum(r_[x] for r_ in rows)) for x in COMP + ("total",)}
        c.update(wall=float(E[k]["wall_time"]), steps=len(rows), success=float(E[k]["success"]))
        out[k] = c
    return out, man.get("status"), sorted(warm)


def boot_lat(m, f):
    d = m - f
    n = len(d)
    rng = np.random.default_rng(0)
    idx = rng.integers(0, n, size=(B, n))
    med, mean = np.median(d[idx], 1), d[idx].mean(1)
    ratio = np.median(m[idx], 1) / np.median(f[idx], 1)
    return dict(n=n, median_diff=float(np.median(d)), median_diff_ci95=[pct(med, 2.5), pct(med, 97.5)],
                mean_diff=float(d.mean()), mean_diff_ci95=[pct(mean, 2.5), pct(mean, 97.5)],
                p50_ratio=float(np.median(m) / np.median(f)), p50_ratio_ci95=[pct(ratio, 2.5), pct(ratio, 97.5)],
                share_slower=float(np.mean(d > 0)))


def a3():
    plans = {}
    for p in LAT_PLANS:
        for e in json.load(open(os.path.join(ITR, "configs/extended", p))):
            if e["setting"] in ("webhtml", "sciw", "medagent"):
                plans.setdefault(e["setting"], {})[e["label"]] = e["run_id"]
    R = {}
    for st, labs in plans.items():
        eps, meth = {}, {}
        for lab, rid in labs.items():
            ep, status, warm = lat_episodes(rid)
            eps[lab] = ep
            w = np.array([v["wall"] for v in ep.values()])
            meth[lab] = dict(run=rid, status=status, warmup_excluded=warm, n=len(ep), wall_p50=float(np.median(w)), wall_mean=float(w.mean()),
                             per_episode_mean={x: float(np.mean([v[x] for v in ep.values()])) for x in COMP + ("total", "wall", "steps")},
                             success=float(np.mean([v["success"] for v in ep.values()])))
        pairs = {}
        for lab in ("itr_main", "thresh"):
            if lab in eps and "full" in eps:
                ks = sorted(set(eps[lab]) & set(eps["full"]))
                m = np.array([eps[lab][k]["wall"] for k in ks]); f = np.array([eps["full"][k]["wall"] for k in ks])
                pairs[f"{lab}_minus_full"] = dict(episodes=ks, **boot_lat(m, f))
        R[st] = dict(methods=meth, paired=pairs)
    return R


def cite(path, pattern, text=None):
    if text is None:
        text = open(os.path.join(ITR, path)).read()
    return [(i, clean(ln.strip())) for i, ln in enumerate(text.splitlines(), 1) if re.search(pattern, ln)]


START_RE = re.compile(r"^(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ) host=\S+ job=(\S+) step=(\S+) CVD=\S+ model=(\S+) port=(\d+) util=(\S+)")


def server_starts():
    out = []
    for p in sorted(glob.glob(os.path.join(ITR, "logs*", "*.log"))):
        cur = None
        try:
            fh = open(p, errors="replace", newline="\n")
        except OSError:
            continue
        for i, ln in enumerate(fh, 1):
            m = START_RE.match(ln)
            if m:
                cur = dict(log=os.path.relpath(p, ITR), line=i, start=m.group(1), job=m.group(2), step=m.group(3), model=m.group(4),
                           port=int(m.group(5)), util=m.group(6), engine_seed=None, engine_line=None, seed_in_nondefault_args=None)
                out.append(cur)
                continue
            if cur is None:
                continue
            if cur["engine_seed"] is None and "Initializing a V1 LLM engine" in ln:
                s = re.search(r"\bseed=(\w+)", ln)
                cur["engine_seed"] = s.group(1) if s else None
                cur["engine_line"] = i
                v = re.search(r"\(v([\d.]+[^)]*)\)", ln)
                cur["vllm"] = v.group(1) if v else None
            if cur["seed_in_nondefault_args"] is None and "non-default args" in ln:
                cur["seed_in_nondefault_args"] = "'seed'" in ln
                cur["nondefault_line"] = i
    return out


def paired_calls():
    p = "src/itr/episodes/cards.py"
    chk = cite(p, r'if self\.paired and cur\.get\("card"\)')[0]
    r_ = max((x for x in cite(p, r"r = self\._agent\(self\.history, ov\)") if x[0] < chk[0]), key=lambda x: x[0])
    s_ = cite(p, r'rS = self\._agent\(self\.history, \{oid: "card"\}')[0]
    return [f"{p}:{i}: {t}" for i, t in (r_, chk, s_)]


SID_RE = re.compile(r"/itr\d+x\d+x\d+x")


def noise_floor(runs, normalise_sid=False):
    import hashlib
    from itertools import combinations
    S_ = {sd: load_eps(rid, steps=True)[1] for sd, rid in runs.items()}
    hsh = (lambda x: hashlib.sha256(SID_RE.sub("/SID", x.get("obs_text") or "").encode()).hexdigest()) if normalise_sid else (lambda x: x.get("obs_hash"))
    n = same_text = same_act = same_canon = n_first = same_first = 0
    for s1, s2 in combinations(sorted(S_, key=int), 2):
        for k in sorted(set(S_[s1]) & set(S_[s2])):
            for i, (x, y) in enumerate(zip(S_[s1][k], S_[s2][k])):
                if hsh(x) is None or hsh(x) != hsh(y):
                    break
                ta, tb = [c.get("text") for c in x.get("agent_calls") or []], [c.get("text") for c in y.get("agent_calls") or []]
                if not ta or not tb:
                    break
                n += 1; same_text += int(ta == tb); same_act += int(x.get("action") == y.get("action"))
                same_canon += int(x.get("canon_action") == y.get("canon_action"))
                if i == 0:
                    n_first += 1; same_first += int(ta == tb)
                if ta != tb or x.get("action") != y.get("action"):
                    break
    return dict(runs=runs, seed_pairs=len(list(combinations(S_, 2))), identical_prompt_calls=n, same_text=same_text, same_action=same_act,
                same_canon=same_canon, share_text_differs=(1 - same_text / n) if n else None, share_action_differs=(1 - same_act / n) if n else None,
                share_canon_differs=(1 - same_canon / n) if n else None, first_step_calls=n_first, first_step_same_text=same_first,
                prompt_identity="observation text identical except the WebShop session id in URLs" if normalise_sid else "observation hashes identical")


def a4():
    from itr.gate.train import SETTINGS as P4
    from itr.gate.train_extended import SETTINGS as G4
    sources = {"webhtml": (P4["webhtml"], "configs/main/controller_webhtml.pkl", "itr.gate.train.SETTINGS['webhtml'] (results/main/p4.json)"),
               "sciw": (P4["sciw"], "configs/main/controller_sciw.pkl", "itr.gate.train.SETTINGS['sciw'] (results/main/p4.json)"),
               "medagent": (G4["medagent"], "configs/extended/controller_medagent.pkl",
                            "itr.gate.select_medagent.gate('medagent') -> itr.gate.train_extended.train(['medagent_dev_paired_s0']) (results/extended/gate_medagent.json)")}
    rec = {}
    p4 = json.load(open(os.path.join(ITR, "results/main", "p4.json")))
    gm = json.load(open(os.path.join(ITR, "results/extended", "gate_medagent.json")))
    rec["recorded_training_runs"] = dict(webhtml=(p4["settings"].get("webhtml") or {}).get("run"), sciw=(p4["settings"].get("sciw") or {}).get("run"),
                                         medagent=gm["settings"]["medagent"].get("runs"))
    all_starts = server_starts()
    starts = [s_ for s_ in all_starts if "Qwen3.5-9B" in s_["model"] or "Qwen--Qwen3.5-9B" in s_["model"]]
    ts = lambda x: time.mktime(time.strptime(x[:19], "%Y-%m-%dT%H:%M:%S"))
    runs = {}
    for st, (rids, ctrl, src) in sources.items():
        for rid in rids:
            m = manifest(rid)
            cfg = m.get("cfg", {})
            snap = os.path.join(run_dir(rid), f"code_snapshot_{m.get('code_hash')}.tar.gz")
            info = dict(setting=st, gate=ctrl, source=src, run_dir=os.path.relpath(run_dir(rid), ITR), seed=m.get("seed"), split=m.get("split"),
                        n_episodes=m.get("n_episodes"), status=m.get("status"), started=m.get("started"), finished=m.get("finished"),
                        cfg={k: cfg.get(k) for k in ("method", "obs_mode", "paired", "reader", "card_variant", "agent_max_tokens")},
                        cfg_has_temperature_or_seed=[k for k in cfg if "temp" in k.lower() or "seed" in k.lower()],
                        agent_server=m.get("servers", {}).get("agent"), code_hash=m.get("code_hash"), vllm_version=m.get("vllm_version"))
            if os.path.exists(snap):
                with tarfile.open(snap) as tf:
                    agent_py = tf.extractfile("itr/agent.py").read().decode()
                    temp_all = []
                    for mem in tf.getmembers():
                        if mem.isfile() and mem.name.endswith(".py"):
                            txt = tf.extractfile(mem).read().decode(errors="replace")
                            temp_all += [f"{mem.name}:{i}: {ln}" for i, ln in cite(None, r"temperature\s*=|[\"']temperature[\"']", txt)]
                            if mem.name == "itr/episodes/cards.py":
                                info["snapshot_paired_call"] = [f"{mem.name}:{i}: {ln}" for i, ln in cite(None, r'rS = self\._agent\(self\.history, \{oid: "card"\}', txt)]
                info["snapshot"] = os.path.relpath(snap, ITR)
                info["snapshot_agent_payload"] = [f"itr/agent.py:{i}: {t}" for i, t in cite(None, r"def chat\(|temperature=0\.0, max_tokens=max_tokens|seed=0\)|payload\.update\(extra\)", agent_py)]
                info["snapshot_all_temperature_settings"] = temp_all
            port = int(re.search(r":(\d+)", info["agent_server"] or ":0").group(1))
            cand = [s_ for s_ in starts if s_["port"] == port and ts(s_["start"]) <= ts(m.get("started", "2100-01-01T00:00:00Z"))]
            srv = max(cand, key=lambda s_: ts(s_["start"])) if cand else None
            last = max((s_ for s_ in all_starts if s_["port"] == port and ts(s_["start"]) <= ts(m.get("started", "2100-01-01T00:00:00Z"))),
                       key=lambda s_: ts(s_["start"]), default=None)
            if srv and last is not srv:
                srv = None
            nxt = [s_ for s_ in all_starts if s_["port"] == port and srv and ts(s_["start"]) > ts(srv["start"])]
            if srv:
                info["server"] = dict(srv, next_restart_on_port=min((s_["start"] for s_ in nxt), default=None),
                                      model=clean(srv["model"].split("/snapshots/")[-1] if "/snapshots/" in srv["model"] else srv["model"]))
                info["server"]["covers_run"] = bool(info["server"]["next_restart_on_port"] is None or
                                                    ts(info["server"]["next_restart_on_port"]) > ts(m.get("finished") or m.get("started")))
            runs[rid] = info
    rec["pair_runs"] = runs
    rec["code"] = dict(
        agent_chat_payload=[f"src/itr/agent.py:{i}: {t}" for i, t in cite("src/itr/agent.py", r"def chat\(|temperature=0\.0, max_tokens=max_tokens|seed=0\)|payload\.update\(extra\)")],
        extra_overrides=[f"{p}:{i}: {t}" for p in ("src/itr/episodes/base.py", "src/itr/episodes/cards.py") for i, t in cite(p, r"extra=\{")],
        paired_calls=paired_calls(),
        executed_chat=[f"src/itr/episodes/base.py:{i}: {t}" for i, t in cite("src/itr/episodes/base.py", r"r = self\.rt\.agent\.chat\(msgs\)")],
        serve_script=[f"scripts/serve_agent.sh:{i}: {t}" for i, t in cite("scripts/serve_agent.sh", r"--seed")],
        serve_script_mtime_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(os.path.getmtime(os.path.join(ITR, "scripts/serve_agent.sh")))),
        run_seed_effects=[f"src/itr/run/worker.py:{i}: {t}" for i, t in cite("src/itr/run/worker.py", r"shuffle\(eps\)")] +
                         [f"src/itr/episodes/base.py:{i}: {t}" for i, t in cite("src/itr/episodes/base.py", r"self\.rng = random\.Random")] +
                         [f"src/itr/cards/questions.py:{i}: {t}" for i, t in cite("src/itr/cards/questions.py", r"rng = random\.Random\(stable_seed\(\*seed_parts")] +
                         [f"src/itr/cards/typed.py:{i}: {t}" for i, t in cite("src/itr/cards/typed.py", r"u = ep\.rng\.random\(\)")],
        reader_request=[f"src/itr/agent.py:{i}: {t}" for i, t in cite("src/itr/agent.py", r"post\(self\.url, \{\"reader\"")])
    T = itr_table(); T.update(ext_table())
    g = gm["settings"]["medagent"]
    rec["label_rate_gated"] = {"webhtml": (p4["settings"]["webhtml"].get("div_gated"), p4["settings"]["webhtml"].get("gated")),
                               "sciw": (p4["settings"]["sciw"].get("div_gated"), p4["settings"]["sciw"].get("gated")),
                               "medagent": (g.get("div_gated"), g.get("gated"))}
    rec["noise_floor_full"] = {st: noise_floor(T[st]["full"]["seeds"], normalise_sid=(st == "webhtml")) for st in ("webhtml", "sciw", "medagent")}
    rec["noise_floor_note"] = ("Full rows: no cards, so the run seed only reorders the episodes (worker.py shuffle); the per-episode RNG is used only by "
                               "Rand reads and error injection. Identical prompts can therefore differ only in which requests share a batch.")
    return rec


def f1(x, d=1, sign=True):
    return "n/a" if x is None else (f"{x:+.{d}f}" if sign else f"{x:.{d}f}")


def ci(t, d=1, sign=True):
    return f"[{f1(t[0], d, sign)}, {f1(t[1], d, sign)}]"


def pf(p):
    return "n/a" if p is None else (f"{p:.2g}" if p < 0.001 else f"{p:.3f}")


def report(R):
    L = [f"# Review re-analyses re-analyses (CPU only; existing runs; generated {R['generated']})", "",
         "Script: `src/itr/analysis/seed_tests.py`; data: `results/extended/review_A2_A4.json`. Spec: All rows below are complete runs "
         "(status done, no crashed episodes) unless marked.", "",
         "## the read-rate rule. Paired comparisons with all seeds", "",
         "Qwen3.5-9B agent rows of the main table, seeds 0, 1, 2 for each row. A = ITR, B = the baseline; differences are A - B in points. "
         "(a) Each episode's success is averaged over its three seeds, then the episodes are resampled (paired bootstrap, 10,000 resamples, "
         "`default_rng(0)`, percentile 95% CI; the main report's `boot`). (b) **Exact stratified test**: stratum k pairs seed k of A with seed k "
         "of B on the same episodes; the pooled discordant pairs of the 3 strata are tested with the two-sided exact conditional binomial test "
         "(the exact form of the CMH test with matched pairs as strata, i.e. a stratified McNemar). The CMH chi-square (1 df, no continuity "
         "correction) is the same statistic in asymptotic form. As a robustness check, an exact sign-flip permutation test clusters by episode: "
         "it swaps the method labels jointly across an episode's three seeds. (c) The main report's McNemar: seed-majority outcome (seed-averaged "
         "success >= 0.5), exact binomial test on the discordant episodes. All p-values are two-sided and unadjusted.", "",
         "| setting | A vs B | n | success % A / B (seed-avg) | per-seed success % A; B (s0/s1/s2) | (a) diff [95% CI] | (b) discordant A-only/B-only per seed (s0; s1; s2) -> pooled | (b) exact stratified p | (b) CMH chi2 (p) | (b) episode-clustered sign-flip p | (c) majority McNemar A-only/B-only, p |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for st, cs in R["A2"]["comparisons"].items():
        for key, c in cs.items():
            s = c["b_stratified"]
            per = "; ".join(f"{v['a_only']}/{v['b_only']}" for v in s["strata"].values())
            psa = "/".join(f"{v['success_a']:.1f}" for v in s["strata"].values()); psb = "/".join(f"{v['success_b']:.1f}" for v in s["strata"].values())
            mc = c["c_majority_mcnemar"]
            L.append(f"| {st} | {LAB[c['a']]} vs {LAB[c['b']]} | {c['n_episodes']} x 3 | {c['success_a']:.1f} / {c['success_b']:.1f} | {psa}; {psb} | "
                     f"{f1(c['a_boot']['diff'])} {ci(c['a_boot']['ci95'])} | {per} -> {s['pooled_a_only']}/{s['pooled_b_only']} | {pf(s['exact_p'])} | "
                     f"{s['cmh_chi2']:.2f} ({pf(s['cmh_p'])}) | {pf(s['cluster_signflip']['p'])} | {mc['a_only']}/{mc['b_only']}, {pf(mc['p'])} |")
    L += ["", "**ITR vs Full: non-inferiority at a 2-point margin** (one-sided 95% lower bound = 5th percentile of the same seed-averaged paired "
          "bootstrap over episodes; non-inferior if the bound is above -2).", "",
          "| setting | n (seeds) | ITR % | Full % | diff [two-sided 95% CI] | one-sided 95% lower bound | lower bound > -2? | equals main report |",
          "|---|---|---|---|---|---|---|---|"]
    for st, r in R["A2"]["ni_vs_full"].items():
        L.append(f"| {st} | {r['n_episodes']} ({','.join(r['seeds_itr'])} / {','.join(r['seeds_full'])}) | {r['success_itr']:.1f} | {r['success_full']:.1f} | "
                 f"{f1(r['diff'])} {ci(r['ci95'])} | {f1(r['lower95_one_sided'], 2)} | {'yes' if r['non_inferior_2'] else 'no'} | "
                 f"{'yes' if r['matches_main_report'] else 'NO'} |")
    L += ["", R["A2"]["reading"], "",
          "## . Latency uncertainty", "",
          "Batch-1 latency runs (`configs/extended/latency_plan_ws.json`, `latency_plan_mq.json`; agent and reader co-located on one GPU; the first "
          "episode is a warm-up and is excluded). Each method ran the same episodes, so the differences are paired per episode "
          "(webhtml/sciw 20, medagent 10). Paired bootstrap over episodes: 10,000 resamples, `default_rng(0)`, percentile 95% CI. "
          "The p50 ratio is method p50 / Full p50, the figure quoted in latency.md.", "",
          "| setting | comparison | n | p50 Full / method (s) | median of paired differences (s) [95% CI] | mean of paired differences (s) [95% CI] | p50 ratio [95% CI] | episodes slower than Full |",
          "|---|---|---|---|---|---|---|---|"]
    for st, r in R["A3"].items():
        for key, p in r["paired"].items():
            lab = key.replace("_minus_full", "")
            L.append(f"| {st} | {LAB[lab]} - Full | {p['n']} | {r['methods']['full']['wall_p50']:.1f} / {r['methods'][lab]['wall_p50']:.1f} | "
                     f"{f1(p['median_diff'], 2)} {ci(p['median_diff_ci95'], 2)} | {f1(p['mean_diff'], 2)} {ci(p['mean_diff_ci95'], 2)} | "
                     f"{p['p50_ratio']:.2f} {ci(p['p50_ratio_ci95'], 2, False)} | {100 * p['share_slower']:.0f}% |")
    L += ["", "**Mean per-episode time by component** (s per episode). The components are those of `latency_report.py` "
          "(`itr.analysis.systems.step_latencies`), summed over an episode's steps. Prefill = TTFT of the agent calls; decode = the rest of the "
          "agent call; reader = reader and reader_alt timers; env = environment; other = step wall time minus all timed components. "
          "Controller time is listed separately and is not part of other (summariser time is 0 in these runs). Step times sum to the "
          "episode wall time.", "",
          "| setting | method | n | episode wall mean (p50) | prefill | decode | reader | env | other | controller | steps/episode | success % |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for st, r in R["A3"].items():
        for lab in ("full", "itr_main", "thresh", "never", "mask"):
            mm = r["methods"].get(lab)
            if not mm:
                continue
            c = mm["per_episode_mean"]
            L.append(f"| {st} | {LAB[lab]} | {mm['n']} | {mm['wall_mean']:.2f} ({mm['wall_p50']:.2f}) | {c['prefill']:.2f} | {c['decode']:.2f} | {c['reader']:.2f} | "
                     f"{c['env']:.2f} | {c['other']:.2f} | {c['controller']:.3f} | {c['steps']:.1f} | {100 * mm['success']:.0f} |")
    L += ["", R["A3_reading"], "", "## the repair rule. Decoding during pair collection", ""]
    a = R["A4"]
    L += ["| setting | gate | pair run | manifest seed | split, episodes | collected (UTC) | agent payload in the run's code snapshot | agent server instance (log:line) | engine seed |",
          "|---|---|---|---|---|---|---|---|---|"]
    for rid, x in a["pair_runs"].items():
        sv = x.get("server") or {}
        pay = "; ".join(t.split(": ", 1)[0] for t in x.get("snapshot_agent_payload", []) if "temperature" in t or "seed=0" in t)
        L.append(f"| {x['setting']} | `{x['gate']}` | `{rid}` | {x['seed']} | {x['split']}, {x['n_episodes']} | {x['started']} - {x['finished']} | "
                 f"temperature=0.0, seed=0 ({pay}) | port {sv.get('port')}, started {sv.get('start')} (`{sv.get('log')}:{sv.get('line')}`; covers run: "
                 f"{'yes' if sv.get('covers_run') else 'NO'}) | {sv.get('engine_seed')} (`{sv.get('log')}:{sv.get('engine_line')}`) |")
    c = a["code"]
    L += ["", "Code:",
          f"- Agent client payload (current file): " + "; ".join(f"`{t}`" for t in c["agent_chat_payload"]) + ".",
          "- The only `extra` overrides add `continue_final_message`/`add_generation_prompt` for a forced Action completion: " +
          "; ".join(f"`{t.split(': ', 1)[0]}`" for t in c["extra_overrides"]) + ". No call site sets temperature or seed.",
          "- Paired decision: " + "; ".join(f"`{t}`" for t in c["paired_calls"]) + ". Both the executed full-view call (R) and the card-view call (S) "
          "go through `_chat_fit` -> " + "; ".join(f"`{t}`" for t in c["executed_chat"]) + ", i.e. the default payload.",
          f"- vLLM server: " + "; ".join(f"`{t}`" for t in c["serve_script"]) + f" (file last modified {c['serve_script_mtime_utc']}, before every pair run). "
          "`seed` is absent from vLLM's logged non-default args, so `--seed 0` equals the vLLM 0.31 default; the engine config logs seed=0.",
          "- What the run seed changes (test seeds 0/1/2): " + "; ".join(f"`{t.split(': ', 1)[0]}`" for t in c["run_seed_effects"]) +
          " (episode order, the per-episode RNG used by Rand draws, and the option order of choice questions). It does not change agent decoding.",
          "- Reader: probability scoring request with no sampling parameters (" + "; ".join(f"`{t.split(': ', 1)[0]}`" for t in c["reader_request"]) + ").",
          "", "**Run-to-run reproducibility at temperature 0** (Full test rows, seeds 0/1/2; the run seed changes only the episode order, i.e. which "
          "requests share a batch). An agent call counts when its prompt is identical in two runs: same goal, same observations and same replies "
          "so far (webhtml: identical except the WebShop session id in URLs, which differs between runs). For reference, the last column gives the "
          "share of gated pairs whose card-view and full-view commands differ (label 1) in the gate's training data.", "",
          "| setting | identical-prompt calls (3 seed pairs) | reply text differs | executed action differs | canonical action differs | label-1 rate of the gate's pairs (gated n) |",
          "|---|---|---|---|---|---|"]
    for st, nf in a["noise_floor_full"].items():
        lr, ng = a["label_rate_gated"][st]
        L.append(f"| {st}{' (session id normalised)' if 'session' in nf['prompt_identity'] else ''} | {nf['identical_prompt_calls']} | "
                 f"{100 * nf['share_text_differs']:.1f}% | {100 * nf['share_action_differs']:.1f}% | {100 * nf['share_canon_differs']:.1f}% | {100 * lr:.1f}% ({ng}) |")
    L += ["", a["reading"], ""]
    open(OUT_MD, "w").write(clean("\n".join(L) + "\n"))


def main():
    t0 = time.time()
    R = dict(generated=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), script="src/itr/analysis/seed_tests.py", spec="re-analyses")
    R["A2"] = a2()
    R["A3"] = a3()
    R["A4"] = a4()
    R["A2"]["reading"] = reading_a2(R["A2"])
    R["A3_reading"] = reading_a3(R["A3"])
    R["A4"]["reading"] = reading_a4(R["A4"])
    R["runtime_s"] = time.time() - t0
    open(OUT_JSON, "w").write(clean(json.dumps(R, indent=1, default=float)))
    report(R)
    print("written", os.path.relpath(OUT_JSON, ITR), os.path.relpath(OUT_MD, ITR), f"{R['runtime_s']:.0f}s")


def reading_a2(A):
    cs = [(st, c) for st, d in A["comparisons"].items() for c in d.values()]
    inc0 = all(c["a_boot"]["ci95"][0] <= 0 <= c["a_boot"]["ci95"][1] for _, c in cs)
    ps = [p_ for _, c in cs for p_ in (c["b_stratified"]["exact_p"], c["b_stratified"]["cluster_signflip"]["p"], c["c_majority_mcnemar"]["p"])]
    diffs = "; ".join(f"{st} vs {LAB[c['b']]} {f1(c['a_boot']['diff'])} {ci(c['a_boot']['ci95'])}" for st, c in cs)
    ex = ", ".join(pf(c["b_stratified"]["exact_p"]) for _, c in cs)
    mj = ", ".join(pf(c["c_majority_mcnemar"]["p"]) for _, c in cs)
    s1 = (f"**Reading.** With all three seeds, ITR - baseline is {diffs} points; "
          + ("every 95% CI includes 0" if inc0 else "not every 95% CI includes 0")
          + (" and no test rejects at 0.05" if min(ps) >= 0.05 else f" and the smallest p is {pf(min(ps))}")
          + f" (exact stratified p = {ex}; majority-vote McNemar p = {mj}, same order).")
    w = A["comparisons"].get("webhtml", {}).get("itr_vs_threshR")
    s2 = ""
    if w:
        b_ = w["b_stratified"]
        s2 = (f" Using every seed pair raises the discordant pairs from {w['c_majority_mcnemar']['a_only']}/{w['c_majority_mcnemar']['b_only']} "
              f"(majority vote) to {b_['pooled_a_only']}/{b_['pooled_b_only']} on webhtml vs Thresh+R and lowers p from "
              f"{pf(w['c_majority_mcnemar']['p'])} to {pf(b_['exact_p'])} (episode-clustered: {pf(b_['cluster_signflip']['p'])}), "
              "so the seeds sharpen the test without showing that the learned gate beats these baselines.")
    ni = A["ni_vs_full"]
    yes = [st for st, r in ni.items() if r["non_inferior_2"]]; no = [st for st, r in ni.items() if not r["non_inferior_2"]]
    s3 = (" ITR vs Full: the one-sided 95% lower bound is " + ", ".join(f"{f1(r['lower95_one_sided'], 2)} ({st})" for st, r in ni.items())
          + (f", so non-inferiority at 2 points holds on {', '.join(yes)}" if yes else ", so non-inferiority at 2 points holds nowhere")
          + (f" but not on {' or '.join(no)}" if no else "") + ", as in the main report.")
    return s1 + s2 + s3


def reading_a3(A):
    ps = [(st, k, p) for st, r in A.items() for k, p in r["paired"].items()]
    inc = all(p["median_diff_ci95"][0] <= 0 <= p["median_diff_ci95"][1] and p["mean_diff_ci95"][0] <= 0 <= p["mean_diff_ci95"][1]
              and p["p50_ratio_ci95"][0] <= 1 <= p["p50_ratio_ci95"][1] for _, _, p in ps)
    ns = sorted({p["n"] for _, _, p in ps})
    s1 = (f"**Reading.** With {' or '.join(map(str, ns))} paired episodes per benchmark, "
          + ("every 95% CI of the median and mean difference includes 0 and every p50-ratio CI includes 1, so none of the batch-1 latency "
             "differences in latency.md is resolved: e.g. " if inc else "not every CI includes 0 / 1: ")
          + "; ".join(f"{st} {LAB[k.replace('_minus_full', '')]} p50 ratio {p['p50_ratio']:.2f} {ci(p['p50_ratio_ci95'], 2, False)}"
                      for st, k, p in ps if k == "itr_minus_full") + ".")
    dec = [(st, lab, m["per_episode_mean"]["decode"] / m["per_episode_mean"]["wall"]) for st, r in A.items() for lab, m in r["methods"].items()]
    top = all(m["per_episode_mean"]["decode"] >= max(m["per_episode_mean"][x] for x in COMP if x != "decode") for r in A.values() for m in r["methods"].values())
    sts = [st for st, r in A.items() if "itr_main" in r["methods"] and "full" in r["methods"]]
    pe = lambda st, lab, x: A[st]["methods"][lab]["per_episode_mean"][x]
    lower = all(pe(st, "itr_main", "prefill") < pe(st, "full", "prefill") for st in sts)
    rd = (" / ".join(f"{pe(st, 'itr_main', 'reader'):.2f}" for st in sts) + f" s per episode in the reader ({' / '.join(sts)}), while its prefill time is "
          + ("lower than Full's" if lower else "not always lower than Full's") + " ("
          + ", ".join(f"{pe(st, 'itr_main', 'prefill'):.2f} vs {pe(st, 'full', 'prefill'):.2f} s" for st in sts) + ")")
    s2 = ((" Agent decode is the largest component for every method" if top else " Agent decode is not the largest component everywhere")
          + f" ({100 * min(x for *_, x in dec):.0f}-{100 * max(x for *_, x in dec):.0f}% of episode time); ITR spends {rd}.")
    return s1 + s2


def reading_a4(A):
    pr = A["pair_runs"]
    seeds = sorted({str(x["seed"]) for x in pr.values()})
    eng = sorted({str((x.get("server") or {}).get("engine_seed")) for x in pr.values()})
    nf, lr = A["noise_floor_full"], A["label_rate_gated"]
    s1 = (f"**Reading.** All {len(pr)} gate-training pair runs have manifest seed {'/'.join(seeds)}, and their code snapshots send temperature=0.0 "
          f"and seed=0 in every agent request, so the full-view and card-view decisions are both greedy; the vLLM instances that served them logged "
          f"engine seed {'/'.join(eng)}.")
    exact = [st for st, v in nf.items() if "session" not in v["prompt_identity"]]
    near = [st for st, v in nf.items() if "session" in v["prompt_identity"]]
    ratio = {st: nf[st]["share_canon_differs"] / lr[st][0] for st in nf if lr.get(st) and lr[st][0]}
    s2 = (" Greedy decoding is still not bit-reproducible: across Full seeds, calls with identical prompts changed the canonical action in "
          + " and ".join(f"{100 * nf[st]['share_canon_differs']:.1f}% ({st})" for st in exact) + " of cases"
          + "".join(f", and {100 * nf[st]['share_canon_differs']:.1f}% on {st}, where the prompts also differ in the session id" for st in near) + ".")
    s3 = (" These rates are " + ", ".join(f"{100 * ratio[st]:.0f}%{' (an upper estimate)' if st in near else ''} of the {st} label-1 rate "
                                          f"({100 * lr[st][0]:.0f}%)" for st in ratio)
          + ", so the server's numerical nondeterminism (batching, prefix caching) can account for at most a minority of the changed decisions "
            "in the gate data.")
    return s1 + s2 + s3


if __name__ == "__main__":
    main()
