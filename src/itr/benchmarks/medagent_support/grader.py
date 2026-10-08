import importlib.util, os, sys, threading, types
import requests
from itr.common import ITR
from itr.benchmarks.medagent_support import fhir

PKG = "itr_medagent_refsol"
REFSOL = os.path.join(ITR, "data", "medagent", "private", "refsol.py")
UTILS = os.path.join(ITR, "envs", "medagentbench_src", "src", "server", "tasks", "medagentbench", "utils.py")
_REF, _LOCK = None, threading.Lock()
_tl = threading.local()


class Msg:
    __slots__ = ("role", "content")

    def __init__(self, role, content):
        self.role, self.content = role, content

    def __repr__(self):
        return f"Msg({self.role!r}, {self.content[:60]!r})"


class _Requests:
    def get(self, url, params=None, headers=None, **kw):
        try:
            r = fhir.http_get(url, params=params, headers=headers)
        except fhir.ServerDown as e:
            _tl.infra = str(e)
            raise
        if r.status_code >= 500:
            _tl.infra = f"HTTP {r.status_code} from the FHIR server during grading"
        return r

    def __getattr__(self, k):
        return getattr(requests, k)


def _quiet(*a, **k):
    return None


def _load(name, path, pre=None):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    m.__package__ = PKG
    for k, v in (pre or {}).items():
        setattr(m, k, v)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def refsol():
    global _REF
    if _REF is None:
        with _LOCK:
            if _REF is None:
                if not os.path.exists(REFSOL):
                    raise RuntimeError(f"refsol.py missing at {REFSOL} (see pilots/medagent/SETUP.md)")
                pkg = types.ModuleType(PKG)
                pkg.__path__ = []
                pkg.__package__ = PKG
                sys.modules[PKG] = pkg
                u = _load(PKG + ".utils", UTILS)
                u.requests = _Requests()
                _REF = _load(PKG + ".refsol", REFSOL, pre={"print": _quiet})
    return _REF


def grade(case, history, result, fhir_api_base):
    ref = refsol()
    fn = getattr(ref, case["id"].split("_")[0])
    results = types.SimpleNamespace(result=result, history=list(history))
    _tl.infra = None
    try:
        ok = fn(case, results, fhir_api_base) is True
    except Exception:
        ok = False
    if _tl.infra:
        raise fhir.ServerDown(_tl.infra)
    return ok
