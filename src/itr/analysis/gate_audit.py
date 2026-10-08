import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse, glob, gzip, hashlib, json, re, time
from multiprocessing import get_context
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from itr.common import ITR
from itr.gate.model import load_controller
from itr.gate.fitting import oof_predict, fit_cv_lr, auroc_ci
from itr.gate import train as P4
from itr.analysis.compare import load_eps
from itr.gate import train_extended as G4

CONF = ["S_lp_mean", "S_lp_min", "S_p_first", "S_conf_missing"]
GATES = {
    "webhtml": dict(builder="itr.gate.train.items_of", items_of=P4.items_of, runs=P4.SETTINGS["webhtml"], with_conf=False,
                    controller="configs/main/controller_webhtml.pkl", frozen=("results/main/p4.json", "webhtml"),
                    itr_rows="webhtml_test_itr3_s{0,1,2} (configs/main/queue.json; method itr3, no dtv, theta 0.5323 = the read-rate rule theta60)"),
    "sciw": dict(builder="itr.gate.train.items_of", items_of=P4.items_of, runs=P4.SETTINGS["sciw"], with_conf=False,
                 controller="configs/main/controller_sciw.pkl", frozen=("results/main/p4.json", "sciw"),
                 itr_rows="sciw_test_itr3_s{0,1,2} (configs/main/queue.json; method itr3, no dtv, theta 0.7191 = the read-rate rule theta60)"),
    "medagent": dict(builder="itr.gate.train_extended.items_of (called by itr.gate.select_medagent.gate)", items_of=G4.items_of,
                     runs=G4.SETTINGS["medagent"], with_conf=True, controller="configs/extended/controller_medagent.pkl",
                     frozen=("results/extended/gate_medagent.json", "medagent"),
                     itr_rows="medagent_test_itr4_s{0,1,2} (configs/extended/queue.json = FROZEN_MEDAGENT.json settings.medagent.itr; method itr4, "
                              "dtv true, theta = Infinity, read_rate_label 0)"),
}
TEST_RUN = "runs/main/webhtml_test_itr3_s0"
PERM_SEED = 20261008


def cite(path, pattern, after=None):
    lines = open(os.path.join(ITR, path)).read().split("\n")
    start = 0
    if after:
        for i, ln in enumerate(lines):
            if re.search(after, ln):
                start = i
                break
    for i in range(start, len(lines)):
        if re.search(pattern, lines[i]):
            return f"{path}:{i + 1}"
    return f"{path}:?"


def sha16(path):
    return hashlib.sha256(open(os.path.join(ITR, path), "rb").read()).hexdigest()[:16]


def auc(y, s):
    y = np.asarray(y)
    return float(roc_auc_score(y, s)) if len(set(y.tolist())) == 2 else float("nan")


def calib_equal_width(p, y, k=10):
    idx = np.minimum((p * k).astype(int), k - 1)
    rows = []
    for b in range(k):
        m = idx == b
        rows.append(dict(bin=f"[{b / k:.1f},{(b + 1) / k:.1f}{']' if b == k - 1 else ')'}", n=int(m.sum()),
                         mean_pred=float(p[m].mean()) if m.any() else None, obs_rate=float(y[m].mean()) if m.any() else None))
    return rows


def calib_equal_count(p, y, k=10):
    order = np.argsort(p, kind="stable")
    rows = []
    for b, ch in enumerate(np.array_split(order, k)):
        if len(ch) == 0:
            continue
        rows.append(dict(bin=b + 1, n=int(len(ch)), p_min=float(p[ch].min()), p_max=float(p[ch].max()), mean_pred=float(p[ch].mean()),
                         obs_rate=float(y[ch].mean())))
    return rows


def ece(p, y, k=10):
    idx = np.minimum((p * k).astype(int), k - 1)
    return float(sum(abs(p[idx == b].mean() - y[idx == b].mean()) * (idx == b).sum() for b in range(k) if (idx == b).any()) / len(p))


def within_episode_shuffle(y, grp_idx, rng):
    yp = y.copy()
    for idx in grp_idx:
        if len(idx) > 1:
            yp[idx] = y[idx][rng.permutation(len(idx))]
    return yp


_W = {}


def _init(X, y, grp, mode):
    _W.update(X=X, y=y, grp=grp, mode=mode, gi=[np.where(grp == g)[0] for g in sorted(set(grp.tolist()))])


def _perm(i):
    rng = np.random.default_rng(PERM_SEED + i)
    y = _W["y"]
    yp = within_episode_shuffle(y, _W["gi"], rng) if _W["mode"] == "within" else y[rng.permutation(len(y))]
    return auc(yp, oof_predict(_W["X"], yp, _W["grp"]))


def oof_predict_splits(X, y, groups, splits, seed=0):
    p = np.full(len(y), np.nan)
    for tr, te in splits:
        if len(set(y[tr])) < 2:
            p[te] = y[tr].mean() if len(tr) else 0.5
            continue
        sc, m, _ = fit_cv_lr(X[tr], y[tr], groups[tr], seed=seed)
        p[te] = m.predict_proba(sc.transform(X[te]))[:, 1]
    return p


def fold_assignment_check(X, y, grp, p_ref, n_seeds=20):
    k = min(5, len(set(grp.tolist())))
    same = oof_predict_splits(X, y, grp, list(GroupKFold(n_splits=k).split(X, y, grp)))
    aucs, base = [], []
    for s in range(n_seeds):
        splits = list(GroupKFold(n_splits=k, shuffle=True, random_state=s).split(X, y, grp))
        aucs.append(auc(y, oof_predict_splits(X, y, grp, splits)))
        p0 = np.full(len(y), np.nan)
        for tr, te in splits:
            p0[te] = y[tr].mean()
        base.append(auc(y, p0))
    return dict(reimplementation_matches_oof_predict=bool(np.allclose(same, p_ref, atol=0, rtol=0)), n_assignments=n_seeds,
                auroc_mean=float(np.mean(aucs)), auroc_min=float(np.min(aucs)), auroc_max=float(np.max(aucs)),
                auroc_p10=float(np.percentile(aucs, 10)), auroc_p90=float(np.percentile(aucs, 90)),
                base_rate_only_auroc_mean=float(np.mean(base)), aurocs=[round(v, 4) for v in aucs])


def perm_test(X, y, grp, obs, B, workers, mode="within"):
    t0 = time.time()
    with get_context("fork").Pool(workers, initializer=_init, initargs=(X, y, grp, mode)) as pool:
        null = np.array(pool.map(_perm, range(B), chunksize=max(1, B // (4 * workers))))
    null = null[np.isfinite(null)]
    return dict(mode=mode, B=int(len(null)), seed_base=PERM_SEED, mean=float(null.mean()), sd=float(null.std(ddof=1)), median=float(np.median(null)),
                p2_5=float(np.percentile(null, 2.5)), p97_5=float(np.percentile(null, 97.5)), min=float(null.min()), max=float(null.max()),
                frac_le_obs=float(np.mean(null <= obs)), frac_ge_obs=float(np.mean(null >= obs)),
                p_le_obs_plus1=float((1 + np.sum(null <= obs)) / (1 + len(null))), z=float((obs - null.mean()) / null.std(ddof=1)),
                obs_within_95=bool(np.percentile(null, 2.5) <= obs <= np.percentile(null, 97.5)), seconds=round(time.time() - t0, 1),
                null=[round(float(v), 5) for v in null])


def label_check(runs):
    seen, n, ok, miss, pos = set(), 0, 0, 0, 0
    for run in runs:
        _, S = load_eps(run, steps=True)
        for eid, steps in S.items():
            if eid in seen:
                continue
            seen.add(eid)
            for s in steps:
                if "label" not in s:
                    continue
                n += 1
                pos += int(s["label"])
                if "canon_R" not in s or "canon_S" not in s:
                    miss += 1
                    continue
                ok += int(int(s["label"]) == int(s["canon_R"] != s["canon_S"]))
    return dict(n_labelled_steps=n, n_positive=pos, n_label_eq_canon_differ=ok, n_missing_canon=miss, all_match=bool(ok == n - miss and miss == 0))


def audit_gate(name, spec, B, workers, global_B=0):
    t0 = time.time()
    its, n_eps = spec["items_of"](spec["runs"])
    g = [x for x in its if not x["forced"]]
    ctrl = load_controller(os.path.join(ITR, spec["controller"]))
    names_all = sorted(k for k in g[0]["f"] if isinstance(g[0]["f"][k], (int, float)))
    names = names_all if spec["with_conf"] else [n for n in names_all if n not in CONF]
    X = np.nan_to_num(np.array([[float(x["f"].get(n, 0.0) or 0.0) for n in names] for x in g]))
    y = np.array([x["y"] for x in g], int)
    grp = np.array([x["episode_id"] for x in g])
    fz_path, fz_key = spec["frozen"]
    fz = json.load(open(os.path.join(ITR, fz_path)))["settings"][fz_key]
    fz_auc = fz.get("auroc") if "auroc" in fz else (fz.get("with_confidence") or {}).get("auroc")
    fz_ci = fz.get("auroc_ci") if "auroc_ci" in fz else (fz.get("with_confidence") or {}).get("auroc_ci")
    R = dict(gate=name, controller=spec["controller"], controller_sha16=sha16(spec["controller"]), item_builder=spec["builder"], training_runs=spec["runs"],
             itr_rows=spec["itr_rows"], controller_meta={k: v for k, v in ctrl.meta.items()},
             episodes=int(n_eps), paired_items=len(its), forced=sum(1 for x in its if x["forced"]),
             forced_by={k: sum(1 for x in its if x["forced"] == k) for k in ("first_obs", "after_invalid", "p_error")},
             gated_items=len(g), gated_episodes=int(len(set(grp.tolist()))), positives_gated=int(y.sum()), positive_rate_gated=float(y.mean()),
             positives_all_paired=int(sum(x["y"] for x in its)), positive_rate_all_paired=float(np.mean([x["y"] for x in its])),
             items_per_gated_episode=dict(min=int(min(np.bincount(np.unique(grp, return_inverse=True)[1]))),
                                          median=float(np.median(np.bincount(np.unique(grp, return_inverse=True)[1]))),
                                          max=int(max(np.bincount(np.unique(grp, return_inverse=True)[1])))),
             episodes_all_pos=int(sum(1 for e in set(grp.tolist()) if y[grp == e].all())),
             episodes_all_neg=int(sum(1 for e in set(grp.tolist()) if not y[grp == e].any())),
             multi_item_episodes=int(sum(1 for e in set(grp.tolist()) if (grp == e).sum() > 1)),
             mixed_label_episodes=int(sum(1 for e in set(grp.tolist()) if 0 < y[grp == e].sum() < (grp == e).sum())),
             items_in_mixed_label_episodes=int(sum((grp == e).sum() for e in set(grp.tolist()) if 0 < y[grp == e].sum() < (grp == e).sum())),
             n_features=len(names), features=names)
    R["label_check"] = label_check(spec["runs"])
    Xs = ctrl.scaler.transform(X)
    p_ctrl = ctrl.predict([x["f"] for x in g])
    p_pp = ctrl.lr.predict_proba(Xs)[:, list(ctrl.lr.classes_).index(1)]
    sc, m, C = fit_cv_lr(X, y, grp)
    R["code_check"] = dict(
        feature_names_match_frozen=bool(list(ctrl.names) == names), sklearn_classes=[int(c) for c in ctrl.lr.classes_],
        controller_kind=ctrl.kind, platt=ctrl.platt,
        max_abs_diff_predict_vs_predict_proba_col1=float(np.max(np.abs(p_ctrl - ctrl.lr.predict_proba(Xs)[:, 1]))),
        max_abs_diff_predict_vs_p_class1=float(np.max(np.abs(p_ctrl - p_pp))),
        refit_C=float(C), frozen_C=float(ctrl.meta.get("C")),
        refit_max_abs_coef_diff=float(np.max(np.abs(m.coef_ - ctrl.lr.coef_))), refit_intercept_diff=float(abs(m.intercept_[0] - ctrl.lr.intercept_[0])),
        refit_max_abs_scaler_mean_diff=float(np.max(np.abs(sc.mean_ - ctrl.scaler.mean_))),
        in_sample_auroc_frozen=auc(y, p_ctrl), in_sample_auroc_frozen_negated=auc(y, -p_ctrl),
        in_sample_pred_range=[float(p_ctrl.min()), float(p_ctrl.max())], in_sample_pred_sd=float(p_ctrl.std()),
        coef_top=dict(sorted(zip(names, [float(c) for c in ctrl.lr.coef_[0]]), key=lambda kv: -abs(kv[1]))[:8]),
        intercept=float(ctrl.lr.intercept_[0]))
    p = oof_predict(X, y, grp)
    a = auc(y, p)
    R["oof"] = dict(auroc=a, auroc_ci=list(auroc_ci(y, p, grp)), auroc_negated=auc(y, -p), frozen_auroc=fz_auc, frozen_auroc_ci=fz_ci,
                    reproduces_frozen=bool(fz_auc is not None and abs(a - fz_auc) < 1e-9), meta_oof_auroc=ctrl.meta.get("oof_auroc"),
                    brier=float(np.mean((p - y) ** 2)), brier_base_rate=float(np.mean((y.mean() - y) ** 2)), ece_10=ece(p, y),
                    pred_range=[float(p.min()), float(p.max())], pred_sd=float(p.std()),
                    calib_equal_width=calib_equal_width(p, y), calib_equal_count=calib_equal_count(p, y))
    k = min(5, len(set(grp.tolist())))
    folds, p0, pc = [], np.full(len(y), np.nan), np.full(len(y), np.nan)
    for f, (tr, te) in enumerate(GroupKFold(n_splits=k).split(X, y, grp)):
        p0[te] = y[tr].mean()
        pc[te] = p[te] - p[te].mean()
        folds.append(dict(fold=f, n_test=int(len(te)), episodes_test=int(len(set(grp[te].tolist()))), pos_rate_test=float(y[te].mean()),
                          pos_rate_train=float(y[tr].mean()), mean_oof_pred_test=float(p[te].mean()), auroc_within_fold=auc(y[te], p[te]),
                          C=float(fit_cv_lr(X[tr], y[tr], grp[tr])[2])))
    wf = [d["auroc_within_fold"] for d in folds if np.isfinite(d["auroc_within_fold"])]
    R["folds"] = dict(k=k, per_fold=folds, mean_within_fold_auroc=float(np.mean(wf)) if wf else None,
                      corr_train_rate_vs_test_rate=float(np.corrcoef([d["pos_rate_train"] for d in folds], [d["pos_rate_test"] for d in folds])[0, 1]),
                      corr_mean_pred_vs_test_rate=float(np.corrcoef([d["mean_oof_pred_test"] for d in folds], [d["pos_rate_test"] for d in folds])[0, 1]),
                      auroc_train_base_rate_only=auc(y, p0), auroc_fold_centred_pred=auc(y, pc))
    R["fold_assignment"] = fold_assignment_check(X, y, grp, p)
    R["perm_within_episode"] = perm_test(X, y, grp, a, B, workers, "within") if B else None
    R["perm_global"] = perm_test(X, y, grp, a, global_B, workers, "global") if global_B else None
    R["seconds"] = round(time.time() - t0, 1)
    return R


def test_deciles(run=TEST_RUN, ctrl_path="configs/main/controller_webhtml.pkl"):
    ctrl = load_controller(os.path.join(ITR, ctrl_path))
    files = sorted(glob.glob(os.path.join(ITR, run, "eps", "*.json.gz")))
    ph, rd, th, feats, n_forced, n_short, n_steps, forced_by = [], [], [], [], 0, 0, 0, {}
    for fp in files:
        d = json.load(gzip.open(fp))
        for s in d["steps"]:
            if "obs_id" not in s:
                continue
            n_steps += 1
            if s.get("forced"):
                n_forced += 1
                forced_by[s["forced"]] = forced_by.get(s["forced"], 0) + 1
                continue
            if s.get("decision") == "short":
                n_short += 1
                continue
            if "p_hat" in s and s.get("decision") in ("read", "skip"):
                ph.append(float(s["p_hat"])); rd.append(int(s["decision"] == "read")); th.append(float(s["theta"])); feats.append(s.get("features") or {})
    ph, rd, th = np.array(ph), np.array(rd), np.array(th)
    p_re = ctrl.predict(feats)
    order = np.argsort(ph, kind="stable")
    dec = []
    for b, ch in enumerate(np.array_split(order, 10)):
        dec.append(dict(decile=b + 1, n=int(len(ch)), p_min=float(ph[ch].min()), p_max=float(ph[ch].max()), p_mean=float(ph[ch].mean()),
                        read_rate=float(rd[ch].mean()), n_read=int(rd[ch].sum())))
    return dict(run=run, controller=ctrl_path, episodes=len(files), observation_steps=n_steps, forced_reads=n_forced, forced_by=forced_by,
                short_not_gated=n_short, gated_decisions=int(len(ph)), read_rate_gated=float(rd.mean()), theta_values=sorted(set(th.tolist())),
                decision_consistent_with_p_ge_theta=bool(np.all(rd == (ph >= th))),
                max_abs_diff_logged_vs_recomputed_p_hat=float(np.max(np.abs(ph - p_re))),
                deciles=dec)


def never_read_check(run="runs/extended/medagent_test_itr4_s0"):
    files = sorted(glob.glob(os.path.join(ITR, run, "eps", "*.json.gz")))
    if not files:
        return None
    n = reads = forced = short = 0
    ths = set()
    for fp in files:
        for s in json.load(gzip.open(fp))["steps"]:
            if "obs_id" not in s:
                continue
            if s.get("forced"):
                forced += 1
            elif s.get("decision") == "short":
                short += 1
            elif "p_hat" in s:
                n += 1
                reads += int(s.get("decision") == "read")
                ths.add(str(s.get("theta")))
    return dict(run=run, episodes=len(files), gated_decisions=n, reads=reads, forced_reads=forced, short_not_gated=short, theta_values=sorted(ths))


def f3(v):
    return "-" if v is None or (isinstance(v, float) and not np.isfinite(v)) else f"{v:.3f}"


def report(out):
    G = out["gates"]
    L = ["## . Gate audit", "",
         f"Generated {out['generated']} by `src/itr/analysis/gate_audit.py` (CPU only; read-only on runs and configs). Numbers: `results/extended/review_A1.json`.", ""]
    bug = out["bug_found"]
    L += [f"**Orientation or label bug found: {'YES - see below' if bug else 'no'}.** " + out["bug_summary"], ""]
    L += ["### Training pairs, label and out-of-fold AUROC", "",
          "| gate (frozen controller) | episodes | paired items | forced (excluded) | gated items (episodes) | positives = changed decisions | C | OOF AUROC [95% CI] | AUROC of negated score | frozen value | in-sample AUROC (frozen ctrl) |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for n, r in G.items():
        o, c = r["oof"], r["code_check"]
        L.append(f"| {n} (`{r['controller']}`, sha {r['controller_sha16']}) | {r['episodes']} | {r['paired_items']} | {r['forced']} | {r['gated_items']} ({r['gated_episodes']}) | "
                 f"{r['positives_gated']} ({100 * r['positive_rate_gated']:.1f}%) | {c['frozen_C']:g} | {f3(o['auroc'])} [{f3(o['auroc_ci'][0])}, {f3(o['auroc_ci'][1])}] | "
                 f"{f3(o['auroc_negated'])} | {f3(o['frozen_auroc'])} ({'reproduced exactly' if o['reproduces_frozen'] else 'NOT reproduced'}) | {f3(c['in_sample_auroc_frozen'])} |")
    L += ["", "Training runs: " + "; ".join(f"{n}: `{'+'.join(r['training_runs'])}`" for n, r in G.items()) + ". ITR rows that load the gate: " +
          "; ".join(f"{n}: {r['itr_rows']}" for n, r in G.items()) + ".", ""]
    L += ["**Label definition.** In a paired-decision run (behaviour Full) the executed agent call sees the full observation and an auxiliary, "
          "never-executed call sees the same history with the current observation replaced by its card; y = 1 iff the canonical commands "
          "differ, y = canon(full-view command) != canon(card-view command). Forced observations (first observation; after an unrepaired invalid "
          "command; p(error) > 0.5) are excluded from training, as at run time. Positives = gated items with y = 1.", ""]
    L += ["**Code check (file:line).**", ""]
    for k, v in out["citations"].items():
        L.append(f"- {k}: `{v}`")
    L.append("")
    for n, r in G.items():
        c, lc = r["code_check"], r["label_check"]
        L.append(f"- {n}: label == 1[canon_R != canon_S] on {lc['n_label_eq_canon_differ']}/{lc['n_labelled_steps']} raw labelled steps "
                 f"(missing canon fields: {lc['n_missing_canon']}); sklearn classes_ = {c['sklearn_classes']}; Controller.predict - predict_proba[:, 1] "
                 f"max |diff| = {c['max_abs_diff_predict_vs_predict_proba_col1']:.1e}; refit with fit_cv_lr reproduces the frozen model (C {c['refit_C']:g} vs {c['frozen_C']:g}, "
                 f"max |coef diff| {c['refit_max_abs_coef_diff']:.1e}, intercept diff {c['refit_intercept_diff']:.1e}); feature names match the frozen list: "
                 f"{c['feature_names_match_frozen']}; in-sample AUROC of the frozen controller vs y = 1: {c['in_sample_auroc_frozen']:.3f} "
                 f"(score range {c['in_sample_pred_range'][0]:.3f}-{c['in_sample_pred_range'][1]:.3f}).")
    t = out.get("test_deciles")
    if t:
        L.append(f"- Run time (webhtml test s0): logged p_hat equals the frozen controller's predict() on the logged features (max |diff| "
                 f"{t['max_abs_diff_logged_vs_recomputed_p_hat']:.1e}); decision == read iff p_hat >= theta on all {t['gated_decisions']} gated decisions: "
                 f"{t['decision_consistent_with_p_ge_theta']}.")
    L.append("")
    L += ["### Calibration (out-of-fold predicted probability; 10 equal-count bins by rank)", "",
          "| gate | " + " | ".join(f"bin {i}" for i in range(1, 11)) + " |", "|---|" + "---|" * 10]
    for n, r in G.items():
        L.append(f"| {n}: n / mean pred / obs rate | " + " | ".join(f"{b['n']} / {b['mean_pred']:.2f} / {b['obs_rate']:.2f}" for b in r["oof"]["calib_equal_count"]) + " |")
    L += ["", "Equal-width bins [0,0.1), ..., [0.9,1] (non-empty bins only; n / mean pred / obs rate):", ""]
    for n, r in G.items():
        o = r["oof"]
        L.append(f"- {n}: " + "; ".join(f"{b['bin']} {b['n']} / {b['mean_pred']:.2f} / {b['obs_rate']:.2f}" for b in o["calib_equal_width"] if b["n"]) +
                 f". Brier {o['brier']:.3f} (base-rate predictor {o['brier_base_rate']:.3f}), ECE {o['ece_10']:.3f}, OOF score range {o['pred_range'][0]:.3f}-{o['pred_range'][1]:.3f}.")
    L += ["", "### Permutation test (same grouped CV refit, OOF AUROC recomputed per shuffle)", "",
          "Main null (as specified): labels shuffled **within episodes**, so every episode keeps its label multiset and every fold keeps its "
          "positive rate. Supplementary null: labels shuffled across all gated items.", "",
          "| gate | observed OOF AUROC | within-episode null: mean (sd) | 2.5% / 97.5% | fraction <= observed | fraction >= observed | observed in 95% range | B | items a within-episode shuffle can move | unrestricted null: mean | 2.5% / 97.5% | fraction <= observed | B |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for n, r in G.items():
        pm, pg = r.get("perm_within_episode"), r.get("perm_global")
        a = f"| {n} | {f3(r['oof']['auroc'])} | "
        a += (f"{pm['mean']:.3f} ({pm['sd']:.3f}) | {pm['p2_5']:.3f} / {pm['p97_5']:.3f} | {pm['frac_le_obs']:.3f} | {pm['frac_ge_obs']:.3f} | "
              f"{'yes' if pm['obs_within_95'] else ('no, above' if r['oof']['auroc'] > pm['p97_5'] else 'no, below')} | {pm['B']} | ") if pm else "not run | | | | | | "
        a += f"{r['items_in_mixed_label_episodes']} of {r['gated_items']} ({r['mixed_label_episodes']} mixed-label episodes) | "
        a += (f"{pg['mean']:.3f} | {pg['p2_5']:.3f} / {pg['p97_5']:.3f} | {pg['frac_le_obs']:.3f} | {pg['B']} |") if pg else "not run | | | |"
        L.append(a)
    L += ["", "**Fold diagnostics** (the GroupKFold of `oof_predict`, unshuffled: it assigns episodes to folds greedily by size, largest first, not at random):", "",
          "| gate | test-fold positive rates | train-fold positive rates | C chosen per fold | mean OOF score per test fold | OOF AUROC of the train-fold base rate alone | mean within-fold AUROC | pooled AUROC, scores centred within folds | OOF AUROC with 20 random episode-to-fold assignments: mean [min, max] |",
          "|---|---|---|---|---|---|---|---|---|"]
    for n, r in G.items():
        fo, fa = r["folds"], r["fold_assignment"]
        L.append(f"| {n} | {', '.join(f'{d['pos_rate_test']:.2f}' for d in fo['per_fold'])} | {', '.join(f'{d['pos_rate_train']:.2f}' for d in fo['per_fold'])} | "
                 f"{', '.join(f'{d['C']:g}' for d in fo['per_fold'])} | {', '.join(f'{d['mean_oof_pred_test']:.2f}' for d in fo['per_fold'])} | "
                 f"{f3(fo['auroc_train_base_rate_only'])} | {f3(fo['mean_within_fold_auroc'])} | {f3(fo['auroc_fold_centred_pred'])} | "
                 f"{fa['auroc_mean']:.3f} [{fa['auroc_min']:.3f}, {fa['auroc_max']:.3f}] |")
    L += ["", "Per gate:", ""] + [f"- {s}" for s in out["readings"]] + [""]
    if t:
        L += [f"### Read rate by gate-score decile, ITR webhtml test seed 0 (`{t['run']}`)", "",
              f"{t['episodes']} episodes; {t['observation_steps']} observations: {t['forced_reads']} forced reads ({', '.join(f'{k} {v}' for k, v in t['forced_by'].items())}), "
              f"{t['short_not_gated']} short (not gated), {t['gated_decisions']} gated decisions with read rate {100 * t['read_rate_gated']:.1f}% at theta "
              f"{', '.join(f'{v:.4f}' for v in t['theta_values'])}.", "",
              "| decile of p_hat | n | p_hat range | mean p_hat | read rate |", "|---|---|---|---|---|"]
        for d in t["deciles"]:
            L.append(f"| {d['decile']} | {d['n']} | {d['p_min']:.3f}-{d['p_max']:.3f} | {d['p_mean']:.3f} | {100 * d['read_rate']:.1f}% |")
        part = [d for d in t["deciles"] if 0 < d["read_rate"] < 1]
        L += ["", "The rule is deterministic (read iff p_hat >= theta), so the read rate is a step at theta" +
              (f": deciles below {part[0]['decile']} are never read, deciles above it always, and decile {part[0]['decile']} (which contains theta) is read "
               f"{100 * part[0]['read_rate']:.1f}% of the time." if len(part) == 1 else ".")]
        nr = out.get("never_read")
        if nr:
            L += ["", f"Medagent check (`{nr['run']}`): {nr['gated_decisions']} gated (decide-then-verify) decisions at theta {', '.join(nr['theta_values'])}, "
                      f"{nr['reads']} reads; {nr['forced_reads']} forced reads and {nr['short_not_gated']} short observations."]
        L.append("")
    L += ["### Interpretation", "", out["interpretation"], ""]
    return "\n".join(L) + "\n"


def where(obs, null):
    return "inside" if null["p2_5"] <= obs <= null["p97_5"] else ("below" if obs < null["p2_5"] else "above")


def degenerate_within(r):
    return r["items_in_mixed_label_episodes"] < 0.25 * r["gated_items"]


def readings(out):
    lines, flags = [], []
    for n, r in out["gates"].items():
        pm, pg, obs = r.get("perm_within_episode"), r.get("perm_global"), r["oof"]["auroc"]
        if not pm:
            continue
        clus = (f"{r['gated_items']} gated items in {r['gated_episodes']} episodes: {r['episodes_all_pos']} all-positive, {r['episodes_all_neg']} all-negative, "
                f"{r['mixed_label_episodes']} mixed ({r['items_in_mixed_label_episodes']} items)")
        base = (f"The train-fold base rate alone gives a pooled OOF AUROC of {r['folds']['auroc_train_base_rate_only']:.3f}; with 20 random "
                f"episode-to-fold assignments the same labels and features give {r['fold_assignment']['auroc_mean']:.3f} on average "
                f"(range {r['fold_assignment']['auroc_min']:.3f}-{r['fold_assignment']['auroc_max']:.3f}).")
        if degenerate_within(r) and pg:
            w = where(obs, pg)
            s = (f"**{n}** ({clus}): the within-episode shuffle can hardly move a label, so its null collapses onto the observed value "
                 f"(mean {pm['mean']:.3f}, sd {pm['sd']:.3f}); the unrestricted shuffle is the informative null: mean {pg['mean']:.3f}, 95% range "
                 f"{pg['p2_5']:.3f}-{pg['p97_5']:.3f}, observed {obs:.3f} {w} it (fraction of null <= observed {pg['frac_le_obs']:.3f}). " + base)
            ref = pg
        else:
            w = where(obs, pm)
            pos = {"below": "below the 2.5th percentile of the within-episode null (the pattern a reversed score or flipped label would produce)",
                   "above": "above the 97.5th percentile of the within-episode null: within episodes the real labels are ranked in the correct direction",
                   "inside": "inside the 95% range of the within-episode null: no evidence of reversal, and no significant within-episode signal"}[w]
            s = f"**{n}** ({clus}): observed {obs:.3f} is {pos} (null mean {pm['mean']:.3f}; fraction of null <= observed {pm['frac_le_obs']:.3f}). " + base
            if pg and where(obs, pg) == "below":
                s += (f" The observed value is below the unrestricted null (mean {pg['mean']:.3f}, 95% range {pg['p2_5']:.3f}-{pg['p97_5']:.3f}) because that "
                      "shuffle destroys the episode clustering of the labels, which is exactly what pulls the pooled AUROC down; it is not the right reference here.")
            ref = pm
        single = [d for d in r["folds"]["per_fold"] if d["episodes_test"] == 1]
        if single:
            s += (" " + "; ".join(f"Fold {d['fold']} is a single episode with {d['n_test']} items (positive rate {d['pos_rate_test']:.2f}), scored by a model "
                                  f"trained on the other episodes (positive rate {d['pos_rate_train']:.2f}): mean OOF score {d['mean_oof_pred_test']:.2f}, "
                                  f"within-fold AUROC {f3(d['auroc_within_fold'])}" for d in single) +
                  f" - together {sum(d['n_test'] for d in single)} of the {r['gated_items']} items.")
        lines.append(s)
        if obs < ref["p2_5"]:
            flags.append(n)
    return lines, flags


def interpret(out):
    G = out["gates"]
    parts = [("Nothing is wired backwards: the label is 1 when the card view changes the canonical command, the frozen controllers output "
              "P(label = 1), refits on the rebuilt pairs reproduce them exactly, and at run time the gate reads when that probability is high.")
             if not out["bug_found"] else "**A code-level orientation or label problem was found (see the code check).**"]
    low = [n for n in ("sciw", "medagent") if n in G and G[n].get("perm_within_episode")]
    if low:
        why = []
        for n in low:
            fo = G[n]["folds"]
            single = [d for d in fo["per_fold"] if d["episodes_test"] == 1]
            if single:
                why.append(f"on {n} the {({1: 'one', 2: 'two', 3: 'three'}).get(len(single), len(single))} longest episode{'s' if len(single) > 1 else ''} ({sum(d['n_test'] for d in single)} of {G[n]['gated_items']} items, "
                           f"{' and '.join(f'{100 * d['pos_rate_test']:.0f}%' for d in single)} changed) each form{'' if len(single) > 1 else 's'} a held-out fold and "
                           f"are scored by models trained on the other, mostly-changed episodes (mean scores {' and '.join(f'{d['mean_oof_pred_test']:.2f}' for d in single)})")
            else:
                why.append(f"on {n} each fold's mean score is essentially its training folds' base rate, which moves against the held-out positive rate "
                           f"(correlation across folds {fo['corr_mean_pred_vs_test_rate']:.2f})")
        base = " and ".join(f"{G[n]['folds']['auroc_train_base_rate_only']:.2f} ({n})" for n in low)
        wf = " and ".join(f"{G[n]['folds']['mean_within_fold_auroc']:.2f}" for n in low)
        parts.append(f"The below-chance {' and '.join(low)} AUROCs come from the episode-grouped cross-validation on few episodes whose rates of changed "
                     f"decisions differ widely: {'; '.join(why)}; a 'model' that outputs only the training folds' share of changed decisions already scores {base}, while the "
                     f"rankings within folds point the right way (mean within-fold AUROC {wf}; few items per fold, so noisy).")
        bits = []
        for n in low:
            r = G[n]; pm, pg, obs = r["perm_within_episode"], r.get("perm_global"), r["oof"]["auroc"]
            if degenerate_within(r) and pg:
                bits.append(f"on {n}, where the within-episode shuffle can hardly move a label ({r['mixed_label_episodes']} mixed-label episode), a full shuffle "
                            f"gives {pg['mean']:.2f} (95% range {pg['p2_5']:.2f}-{pg['p97_5']:.2f}; observed {obs:.2f} {where(obs, pg)})")
            else:
                w = where(obs, pm)
                bits.append(f"shuffling labels within episodes gives a null mean of {pm['mean']:.2f} on {n} (95% range {pm['p2_5']:.2f}-{pm['p97_5']:.2f}; observed "
                            f"{obs:.2f} {w}{', in the upper tail' if (w == 'inside' and pm['frac_le_obs'] >= 0.9) else ''})")
        parts.append("The permutation tests agree: " + "; ".join(bits) + (
            " - so these are small-sample grouped-CV artefacts, and no observed value falls below its null, as a reversed score would."
            if not out["perm_flags"] else f" - but {', '.join(out['perm_flags'])} falls below its null and needs a closer look."))
    tail = []
    w = (G.get("webhtml") or {}).get("perm_within_episode")
    if w:
        tail.append(f"webhtml's {G['webhtml']['oof']['auroc']:.2f} {'sits at' if abs(G['webhtml']['oof']['auroc'] - w['mean']) < 0.02 else 'is inside'} its "
                    f"within-episode null (mean {w['mean']:.2f})" if w["obs_within_95"] else f"webhtml's {G['webhtml']['oof']['auroc']:.2f} is outside its null")
    if "medagent" in G:
        nr = out.get("never_read")
        tail.append("medagent's frozen ITR rows use theta = Infinity, so that gate never triggers a read" +
                    (f" ({nr['reads']} reads in {nr['gated_decisions']} gated decisions on test seed 0)" if nr else ""))
    if tail:
        parts.append("None of this makes the gates good rankers: " + "; ".join(tail) + ".")
    return " ".join(parts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--perm", type=int, default=200)
    ap.add_argument("--global-perm", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--gates", default="webhtml,sciw,medagent")
    ap.add_argument("--no-test", action="store_true")
    a = ap.parse_args()
    out = dict(generated=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), spec="", perm_B=a.perm,
               perm_seed_base=PERM_SEED, gates={})
    out["citations"] = {
        "card-view (aux, never executed) call in a paired run": cite("src/itr/episodes/cards.py", r'rS = self._agent\(self.history, \{oid: "card"\}'),
        "executed call sees the full observation in a paired run": cite("src/itr/episodes/cards.py", r"if self.paired:\s+# behaviour = Full"),
        "canonical full-view command cR": cite("src/itr/episodes/cards.py", r'cR = canon\(self.env_name, r\["action"\]'),
        "canonical card-view command cS": cite("src/itr/episodes/cards.py", r'cS = canon\(self.env_name, rS\["action"\]'),
        "label = int(cR != cS) (ExtendedEpisode inherits this _decide)": cite("src/itr/episodes/cards.py", r"label=int\(cR != cS\)"),
        "webhtml/sciw items: y = label, forced rules": cite("src/itr/gate/train.py", r'y=int\(s\["label"\]\)') + ", " + cite("src/itr/gate/train.py", r'forced = "first_obs"'),
        "webhtml/sciw gated = not forced; OOF; final fit": cite("src/itr/gate/train.py", r'g = \[x for x in its if not x\["forced"\]\]') + ", " +
            cite("src/itr/gate/train.py", r"p = oof_predict\(X, y, grp\)") + ", " + cite("src/itr/gate/train.py", r"sc, m, C = fit_cv_lr\(X, y, grp\)"),
        "medagent items: y = label, forced rules; gated; OOF; final fit": cite("src/itr/gate/train_extended.py", r'y=int\(s\["label"\]\)') + ", " +
            cite("src/itr/gate/train_extended.py", r'forced = "first_obs"') + ", " + cite("src/itr/gate/train_extended.py", r'g = \[x for x in its if not x\["forced"\]\]') + ", " +
            cite("src/itr/gate/train_extended.py", r"p = oof_predict\(X, y, grp\)") + ", " + cite("src/itr/gate/train_extended.py", r"sc, m, C = fit_cv_lr\(X, y, grp\)"),
        "medagent gate entry point": cite("src/itr/gate/select_medagent.py", r"r, ctrl = train\(name"),
        "LogisticRegression fit (final model)": cite("src/itr/gate/fitting.py", r"m = LogisticRegression\(C=best\[1\]"),
        "OOF score = predict_proba[:, 1]": cite("src/itr/gate/fitting.py", r"p\[te\] = m.predict_proba\(sc.transform\(X\[te\]\)\)\[:, 1\]"),
        "Controller.raw = decision_function (log-odds of classes_[1])": cite("src/itr/gate/model.py", r"return self.lr.decision_function\(X\)"),
        "Controller.predict = sigmoid(raw)": cite("src/itr/gate/model.py", r"return 1.0 / \(1.0 \+ np.exp\(-z\)\)"),
        "run time: controller loaded from cfg['controller']": cite("src/itr/cards/typed.py", r'self.ctrl = load_controller\(cfg\["controller"\]\)'),
        "run time (webhtml  cards): a1_decide hands the card features to rule_and_mode": cite("src/itr/cards/typed.py", r"return gate.rule_and_mode\(o, f, info\)"),
        "run time (medagent, ExtendedGate): decide hands the card features to rule_and_mode (dtv -> pending)": cite("src/itr/cards/extended.py", r"return self.rule_and_mode\(o, f, info\)") + ", " +
            cite("src/itr/cards/typed.py", r'return "pending", "card", dict\(info, dtv_pending=True\)'),
        "run time (webhtml/sciw, no dtv): p = predict_one, read iff p >= theta": cite("src/itr/cards/typed.py", r"p = self.ctrl.predict_one\(f\)", after=r"def rule_and_mode") + ", " +
            cite("src/itr/cards/typed.py", r'dec = "read" if p >= self.theta else "skip"'),
        "run time (medagent, dtv): p = predict_one, read iff p >= theta": cite("src/itr/episodes/cards.py", r"p = self.gate.ctrl.predict_one\(f\)") + ", " +
            cite("src/itr/episodes/cards.py", r"if p >= self.gate.theta:"),
    }
    for n in a.gates.split(","):
        print(f"[{time.strftime('%H:%M:%S')}] gate {n} ...", flush=True)
        out["gates"][n] = audit_gate(n, GATES[n], a.perm, a.workers, a.global_perm)
        r = out["gates"][n]
        print(f"  {n}: gated {r['gated_items']} pos {r['positives_gated']} OOF {r['oof']['auroc']:.4f} (frozen {r['oof']['frozen_auroc']}) "
              f"perm {None if not r['perm_within_episode'] else (round(r['perm_within_episode']['mean'], 3), r['perm_within_episode']['frac_le_obs'])} "
              f"{r['seconds']}s", flush=True)
    if not a.no_test:
        out["test_deciles"] = test_deciles()
        out["never_read"] = never_read_check()
    problems = []
    for n, r in out["gates"].items():
        c, lc = r["code_check"], r["label_check"]
        if c["sklearn_classes"] != [0, 1] or c["max_abs_diff_predict_vs_p_class1"] > 1e-9:
            problems.append(f"{n}: controller output is not P(y=1)")
        if not lc["all_match"]:
            problems.append(f"{n}: label != 1[canon_R != canon_S] on some steps")
        if not c["feature_names_match_frozen"]:
            problems.append(f"{n}: feature list differs from the frozen controller")
        if c["refit_max_abs_coef_diff"] > 1e-6 or c["refit_C"] != c["frozen_C"]:
            problems.append(f"{n}: refit does not reproduce the frozen controller")
        if not (c["in_sample_auroc_frozen"] > 0.5):
            problems.append(f"{n}: frozen controller ranks y=1 below y=0 in sample")
    t = out.get("test_deciles")
    if t and (not t["decision_consistent_with_p_ge_theta"] or t["max_abs_diff_logged_vs_recomputed_p_hat"] > 1e-6):
        problems.append("webhtml test s0: logged decisions/p_hat inconsistent with the frozen controller")
    out["bug_found"] = bool(problems)
    out["problems"] = problems
    out["readings"], out["perm_flags"] = readings(out)
    out["bug_summary"] = ("Problems: " + "; ".join(problems) + ".") if problems else \
        "Labels are 1[canonical full-view command != canonical card-view command] on every raw labelled step; the frozen controllers are " \
        "sklearn LogisticRegression with classes_ [0, 1], their output equals predict_proba[:, 1] = P(y=1), a refit on the rebuilt pairs " \
        "reproduces them exactly, and the run-time rule reads when that probability is >= theta."
    out["bug_summary"] += (" The permutation test puts no observed AUROC below its informative null." if not out["perm_flags"] else
                           f" **Permutation flag:** observed AUROC below its informative null on {', '.join(out['perm_flags'])}.")
    out["interpretation"] = interpret(out)
    os.makedirs(os.path.join(ITR, "results/extended"), exist_ok=True)
    json.dump(out, open(os.path.join(ITR, "results/extended", "review_A1.json"), "w"), indent=1, default=float)
    open(os.path.join(ITR, "reports/extended", ".review_A1.md"), "w").write(report(out))
    print(report(out))


if __name__ == "__main__":
    main()
