import json, os, time
import numpy as np
from sklearn.metrics import roc_auc_score
from itr.common import ITR
from itr.gate.model import Controller, load_controller
from itr.gate.train import SETTINGS, CONF, items_of
from itr.gate.fitting import fit_cv_lr, oof_predict, auroc_ci


def main():
    its, n_eps = items_of(SETTINGS["webhtml"])
    g = [x for x in its if not x["forced"]]
    all_names = sorted(k for k in g[0]["f"] if isinstance(g[0]["f"][k], (int, float)))
    names_full = [n for n in all_names if n not in CONF]
    frozen = load_controller(os.path.join(ITR, "configs/main/controller_webhtml.pkl"))
    names = ["logL"] + [n for n in names_full if n.startswith("page_")]
    y = np.array([x["y"] for x in g], int); grp = np.array([x["episode_id"] for x in g])
    out = dict(generated=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), pairs=len(its), gated=len(g), episodes=n_eps,
               positives=int(y.sum()), names=names, names_full_match_frozen=(names_full == list(frozen.names)))
    for tag, nm in (("full", names_full), ("lengate", names)):
        X = np.nan_to_num(np.array([[float(x["f"].get(n, 0.0) or 0.0) for n in nm] for x in g]))
        p = oof_predict(X, y, grp)
        out[tag] = dict(oof_auroc=float(roc_auc_score(y, p)), oof_auroc_ci=auroc_ci(y, p, grp), theta60=float(np.quantile(p, 0.40)),
                        oof_read_rate_at_theta60=float(np.mean(p >= np.quantile(p, 0.40))))
        if tag == "lengate":
            sc, m, C = fit_cv_lr(X, y, grp)
            Controller(nm, sc, m, meta=dict(C=C, theta=out[tag]["theta60"], setting="webhtml", n=len(g), oof_auroc=out[tag]["oof_auroc"],
                                            rule="theta = 40th percentile of own out-of-fold scores (ITR's 60%-read rule)",
                                            features="logL + page-type one-hot", source="the run specification length/page-type gate")).save(
                os.path.join(ITR, "configs/extended/controller_webhtml_lengate.pkl"))
            out[tag]["C"] = float(C); out[tag]["coef"] = dict(zip(nm, [float(c) for c in m.coef_[0]]))
    out["frozen_itr_theta"] = 0.5322916853519987
    json.dump(out, open(os.path.join(ITR, "results/extended/review_lengate.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "names"}, indent=1, default=str)[:1500])


if __name__ == "__main__":
    main()
