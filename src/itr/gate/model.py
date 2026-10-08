import math, pickle
import numpy as np
from scipy.stats import binom
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler


class Controller:
    def __init__(self, names, scaler, lr, platt=None, meta=None, kind="lr"):
        self.names, self.scaler, self.lr, self.platt, self.meta, self.kind = names, scaler, lr, platt, meta or {}, kind

    def _X(self, feats_list):
        X = np.array([[float(f.get(n, 0.0) or 0.0) for n in self.names] for f in feats_list], dtype=np.float64)
        return np.nan_to_num(X)

    def raw(self, feats_list):
        if len(feats_list) == 0:
            return np.zeros(0)
        X = self._X(feats_list)
        if self.scaler is not None:
            X = self.scaler.transform(X)
        if self.kind == "lr":
            return self.lr.decision_function(X)
        p = np.clip(self.lr.predict_proba(X)[:, 1], 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p))

    def predict(self, feats_list):
        z = self.raw(feats_list)
        if self.platt is not None:
            a, b = self.platt
            z = a * z + b
        return 1.0 / (1.0 + np.exp(-z))

    def predict_one(self, feats):
        return float(self.predict([feats])[0])

    def save(self, path):
        pickle.dump(self, open(path, "wb"))


class _GateUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        return super().find_class("itr.gate.model" if module == "itr.controller" else module, name)


def load_controller(path):
    with open(path, "rb") as f:
        return _GateUnpickler(f).load()


def fit_lr(F_tr, y_tr, F_dev, y_dev, names, Cs=(0.01, 0.1, 1, 10), seed=0):
    Xtr = np.nan_to_num(np.array([[float(f.get(n, 0.0) or 0.0) for n in names] for f in F_tr]))
    Xdv = np.nan_to_num(np.array([[float(f.get(n, 0.0) or 0.0) for n in names] for f in F_dev]))
    sc = StandardScaler().fit(Xtr)
    best = None
    for C in Cs:
        lr = LogisticRegression(C=C, max_iter=5000, random_state=seed).fit(sc.transform(Xtr), y_tr)
        p = lr.predict_proba(sc.transform(Xdv))[:, 1]
        ll = log_loss(y_dev, p, labels=[0, 1])
        if best is None or ll < best[0]:
            best = (ll, C, lr)
    ll, C, lr = best
    ctrl = Controller(list(names), sc, lr, meta=dict(C=C, dev_logloss=ll, n_train=len(y_tr), n_dev=len(y_dev)))
    try:
        ctrl.meta["dev_auroc"] = float(roc_auc_score(y_dev, ctrl.predict(F_dev)))
    except ValueError:
        ctrl.meta["dev_auroc"] = float("nan")
    return ctrl


def platt(ctrl, F_cal, y_cal):
    z = ctrl.raw(F_cal).reshape(-1, 1)
    m = LogisticRegression(C=1e6, max_iter=5000).fit(z, y_cal)
    ctrl.platt = (float(m.coef_[0, 0]), float(m.intercept_[0]))
    ctrl.meta["platt"] = ctrl.platt
    ctrl.meta["n_cal"] = len(y_cal)
    return ctrl


def gate_curve(score, y, forced, direction="read_if_high", grid=None):
    score, y, forced = np.asarray(score, float), np.asarray(y, int), np.asarray(forced, bool)
    if grid is None:
        u = np.unique(score[~forced]) if (~forced).any() else np.array([0.0])
        grid = np.concatenate([[-np.inf], u, [np.inf]]) if direction == "read_if_high" else np.concatenate([[-np.inf], u, [np.inf]])
    n = len(y)
    out = []
    for thr in grid:
        read = forced | ((score >= thr) if direction == "read_if_high" else (score < thr))
        rr = read.mean() if n else 0.0
        hs = ((~read) & (y == 1)).sum() / n if n else 0.0
        out.append((float(thr), float(rr), float(hs)))
    return out


def pick_threshold(curve, max_hs=0.05, direction="read_if_high"):
    ok = [c for c in curve if c[2] <= max_hs + 1e-12]
    if not ok:
        return None
    return min(ok, key=lambda c: (c[1], -c[0] if direction == "read_if_high" else c[0]))


def read_at(curve, max_hs=0.05):
    ok = [c[1] for c in curve if c[2] <= max_hs + 1e-12]
    return min(ok) if ok else 1.0


def _h1(a, b):
    a = min(max(a, 1e-12), 1 - 1e-12); b = min(max(b, 1e-12), 1 - 1e-12)
    return a * math.log(a / b) + (1 - a) * math.log((1 - a) / (1 - b))


def hb_pvalue(rhat, n, alpha):
    hoef = math.exp(-n * _h1(min(rhat, alpha), alpha)) if rhat < alpha else 1.0
    bent = math.e * binom.cdf(math.ceil(n * rhat), n, alpha)
    return min(hoef, bent, 1.0)


def ltt_threshold(episodes, alpha=0.05, delta=0.1, grid=None):
    if grid is None:
        grid = np.linspace(0.0, 1.0, 201)
    n = len(episodes)
    last = None
    trace = []
    for th in grid:
        R = []
        for e in episodes:
            p, y, f = np.asarray(e["p"]), np.asarray(e["y"]), np.asarray(e["forced"], bool)
            T = max(e.get("T") or len(y), 1)
            R.append(float(((~f) & (p < th) & (y == 1)).sum()) / T)
        rhat = float(np.mean(R)) if R else 0.0
        pv = hb_pvalue(rhat, n, alpha)
        trace.append((float(th), rhat, pv))
        if pv <= delta:
            last = float(th)
        else:
            break
    return (last if last is not None else 0.0), trace


class ConstController(Controller):
    def __init__(self, p=0.5):
        super().__init__([], None, None, meta=dict(const=p), kind="const")
        self.p = p

    def predict(self, feats_list):
        return np.full(len(feats_list), self.p)

    def raw(self, feats_list):
        return np.full(len(feats_list), 50.0 if self.p >= 1 else 0.0)
