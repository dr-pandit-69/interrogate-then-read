import ast, datetime as _dt, json, os, re, threading
from urllib.parse import urlsplit, parse_qsl
from itr.common import ITR, ntok, agent_tokenizer
from itr.benchmarks.base import BaseEnv, StepResult
from itr.prompts import base as P
from itr.benchmarks.medagent_support import fhir, grader

NAME = "medagent"
ENV_MODES = {"medagent": {}}
FHIR_BASE = os.environ.get("MEDAGENT_FHIR_BASE", "http://localhost:28500/fhir/")
STEP_LIMIT = 8
AGENT_MAX_TOKENS = 512
OBS_CAP = 12000
SPLITS_FILE = "configs/extended/medagent_splits.json"
SRC = os.path.join(ITR, "envs", "medagentbench_src")
DATA_FILE = os.path.join(SRC, "data", "medagentbench", "test_data_closed_loop.json")
FUNC_FILE = os.path.join(SRC, "data", "medagentbench", "funcs_v1.json")

GRAMMAR = ("GET <api_base><Resource>?<param>=<value>&..., POST <api_base><Resource> <JSON payload on the same line>, "
           "FINISH([answer1, answer2, ...]) (a JSON-loadable list)")
P.ACTION_GRAMMAR.setdefault(NAME, GRAMMAR)
SIGNATURES = [f"GET {FHIR_BASE}<Resource>?<param>=<value>&...", f"POST {FHIR_BASE}<Resource> <JSON payload on the same line>",
              "FINISH([answer1, answer2, ...])"]

PROMPT = """You are an expert in using FHIR functions to assist medical professionals. You are given a question and a set of possible functions. Based on the question, you will need to make one or more function/tool calls to achieve the purpose.

1. If you decide to invoke a GET function, you MUST put it in the format of
GET url?param_name1=param_value1&param_name2=param_value2...

2. If you decide to invoke a POST function, you MUST put it in the format of
POST url [your payload data in JSON format, on the same line]

3. If you have got answers for all the questions and finished all the requested tasks, you MUST call to finish the conversation in the format of (make sure the list is JSON loadable.)
FINISH([answer1, answer2, ...])

Your action must be in the format of one of the three cases, and you can call only one function each time.

Here is a list of functions in JSON format that you can invoke. Note that you should use {api_base} as the api_base.
{functions}

Context: {context}
Question: {question}"""
GET_PREFIX = "Here is the response from the GET request:\n"
GET_SUFFIX = ". Please call FINISH if you have got answers for all the questions and finished all the requested tasks"
POST_OK = ("POST request accepted and executed successfully. Please call FINISH if you have got answers for all the questions and finished "
           "all the requested tasks")
FORMS = "Valid actions: GET <url>?<params> | POST <url> <JSON> | FINISH([...])."
MSG_INVALID = "Invalid action. " + FORMS
MSG_URL = f"Invalid action: the url must start with the api_base {FHIR_BASE}"
MSG_POST = "Invalid POST request: the payload must be valid JSON on the same line, after the url."
MSG_FINISH = "Invalid FINISH: use a JSON list, e.g. FINISH([\"text\", 3.5]) or FINISH([])."
TRUNC = "[… truncated]"

_TASKS, _FUNCS, _TL = None, None, threading.Lock()


def tasks():
    global _TASKS
    if _TASKS is None:
        with _TL:
            if _TASKS is None:
                _TASKS = {d["id"]: d for d in json.load(open(DATA_FILE))}
    return _TASKS


def funcs_json():
    global _FUNCS
    if _FUNCS is None:
        _FUNCS = json.dumps(json.load(open(FUNC_FILE)))
    return _FUNCS


def render_prompt(case, base=FHIR_BASE):
    return PROMPT.format(api_base=base, functions=funcs_json(), context=case["context"], question=case["instruction"])


_GET = re.compile(r"^GET\s+(\S.*)$", re.S)
_POST = re.compile(r"^POST\s+(\S+)(.*)$", re.S)
_FIN = re.compile(r"^FINISH\((.*)\)$", re.S)


def parse(action):
    a = (action or "").strip()
    m = _GET.match(a)
    if m:
        return "GET", m.group(1).strip(), None, None
    m = _POST.match(a)
    if m:
        url, rest = m.group(1), m.group(2)
        k = min([i for i in (url.find("{"), url.find("[")) if i > 0] or [len(url)])
        url, rest = url[:k], url[k:] + rest
        return "POST", url, rest.strip(), None
    m = _FIN.match(a)
    if m:
        return "FINISH", None, None, m.group(1)
    return None, None, None, None


def _base(env):
    return getattr(env, "base", None) or FHIR_BASE


def url_ok(url, base=FHIR_BASE):
    b = base.rstrip("/")
    return bool(url) and (url.startswith(b + "/") or url.startswith(b + "?")) and len(url) > len(b) + 1


def _json_ok(s):
    try:
        json.loads(s)
        return True
    except Exception:
        return False


def _json_list(s):
    try:
        v = json.loads(s)
    except Exception:
        return None
    return v if isinstance(v, list) else None


def valid(action, env=None):
    v, url, payload, inner = parse(action)
    if v == "GET":
        return url_ok(url, _base(env))
    if v == "POST":
        return url_ok(url, _base(env)) and bool(payload) and _json_ok(payload)
    if v == "FINISH":
        return _json_list(inner) is not None
    return False


_ALT_BASE = re.compile(r"^(?:\{api_base\}|<api_base>|api_base|https?://[^/\s?#]+(?:/fhir)?)/*(?=[A-Z?])")


def _fix_url(url, base):
    u = url.strip().strip("'\"`<>").strip()
    m = _ALT_BASE.match(u)
    if m:
        u = base + u[m.end():] if not u[m.end():].startswith("?") else base.rstrip("/") + u[m.end():]
    return u


def _py_literal(s, kinds):
    try:
        v = ast.literal_eval(s.strip())
    except Exception:
        return None
    if not isinstance(v, kinds):
        return None
    try:
        return json.dumps(v, ensure_ascii=False)
    except Exception:
        return None


def r1(action, env=None):
    a0 = (action or "").strip()
    a = a0.strip("`").strip()
    base = _base(env)
    m = re.match(r"^(get|post|finish)\b\s*(.*)$", a, re.I | re.S)
    if not m:
        return None
    verb, rest = m.group(1).upper(), m.group(2).strip()
    x = None
    if verb == "FINISH":
        mm = re.match(r"^\((.*)\)\s*[.;]?$", rest, re.S)
        if mm:
            inner = mm.group(1).strip()
            if _json_list(inner) is None:
                inner = _py_literal(inner, (list,))
            x = f"FINISH({inner})" if inner is not None else None
    elif verb == "GET":
        x = f"GET {_fix_url(rest, base)}" if rest else None
    else:
        _, url, payload, _ = parse("POST " + rest)
        if url and payload:
            p = payload.rstrip(";`").strip()
            if not _json_ok(p):
                p = _py_literal(p, (dict, list))
            x = f"POST {_fix_url(url, base)} {p}" if p else None
    return x if x and x != a0 and valid(x, env) else None


def candidates(action, env=None):
    return []


def is_terminal(action):
    return bool(re.match(r"^\s*`*\s*finish\b", action or "", re.I))


def _canon_url(url):
    s = urlsplit(url.strip())
    path = re.sub(r"/+", "/", s.path).rstrip("/")
    q = sorted((k, v) for k, v in parse_qsl(s.query, keep_blank_values=True) if k != "_format")
    return f"{s.scheme}://{s.netloc}{path}" + ("?" + "&".join(f"{k}={v}" for k, v in q) if q else "")


def canon(action):
    a = (action or "").strip()
    x = r1(a) or a
    v, url, payload, inner = parse(x)
    try:
        if v == "GET":
            return "GET " + _canon_url(url)
        if v == "POST":
            return f"POST {_canon_url(url)} " + json.dumps(json.loads(payload), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        if v == "FINISH":
            return "FINISH(" + json.dumps(json.loads(inner), separators=(",", ":"), ensure_ascii=False) + ")"
    except Exception:
        pass
    return re.sub(r"\s+", " ", a)


def cap_text(text, cap=OBS_CAP):
    tok = agent_tokenizer()
    enc = tok.encode(text, add_special_tokens=False)
    n = len(enc.ids)
    if n <= cap:
        return text, False, n
    room = cap - 8
    end = enc.offsets[room][0]
    cut = text.rfind("\n", 0, end)
    body = text[:cut] if cut > 0 else text[:end]
    return body + "\n" + TRUNC, True, n


class MedAgentEnv(BaseEnv):
    name = NAME
    step_limit = STEP_LIMIT

    def __init__(self, base=None, cap=OBS_CAP):
        self.base = base or FHIR_BASE
        self.cap = cap
        self.case, self.hist = None, []

    def reset(self, episode_id):
        self.case = tasks()[episode_id]
        prompt = render_prompt(self.case, self.base)
        self.hist = [grader.Msg("user", prompt)]
        self.n = dict(get=0, post=0, post_accepted=0, invalid=0, truncated=0, get_errors=0)
        self.state = {}
        return dict(goal=self.case["instruction"].strip(), obs=prompt, task_type=self.case["id"].split("_")[0])

    def _turn(self, agent_content, obs):
        self.hist.append(grader.Msg("agent", agent_content))
        self.hist.append(grader.Msg("user", obs))

    def _invalid(self, a, msg, **info):
        self.n["invalid"] += 1
        self._turn(a, msg)
        return StepResult(obs=msg, reward=0.0, done=False, score=0.0, success=False, invalid=True, info=dict(info, invalid_reason=msg[:60]))

    def step(self, action):
        a = (action or "").strip()
        v, url, payload, inner = parse(a)
        if v == "GET":
            if not url_ok(url, self.base):
                return self._invalid(a, MSG_URL, kind="GET")
            self.n["get"] += 1
            res = fhir.send_get_request(url + "&_format=json")
            if "data" in res:
                data = res["data"] if isinstance(res["data"], str) else f"{res['data']}"
                shown, trunc, n_raw = cap_text(data, self.cap)
                self.n["truncated"] += int(trunc)
                obs = f"{GET_PREFIX}{shown}{GET_SUFFIX}"
                info = dict(kind="GET", raw_tokens=n_raw, truncated=trunc, http_status=res.get("status_code"))
            else:
                self.n["get_errors"] += 1
                obs = f"Error in sending the GET request: {res['error']}"
                info = dict(kind="GET", get_error=str(res["error"])[:300])
            self._turn(f"GET {url}", obs)
            return StepResult(obs=obs, reward=0.0, done=False, score=0.0, success=False, invalid=False, info=info)
        if v == "POST":
            self.n["post"] += 1
            if not url_ok(url, self.base):
                return self._invalid(a, MSG_URL, kind="POST")
            if not payload or not _json_ok(payload):
                return self._invalid(a, MSG_POST, kind="POST", json_error=True)
            self.n["post_accepted"] += 1
            self._turn(f"POST {url}\n{payload}", POST_OK)
            return StepResult(obs=POST_OK, reward=0.0, done=False, score=0.0, success=False, invalid=False,
                              info=dict(kind="POST", resource=url[len(self.base):].split("?")[0], payload_chars=len(payload)))
        if v == "FINISH":
            if _json_list(inner) is None:
                return self._invalid(a, MSG_FINISH, kind="FINISH")
            self.hist.append(grader.Msg("agent", a))
            ok = grader.grade(self.case, self.hist, inner, self.base)
            return StepResult(obs="Task finished.", reward=float(ok), done=True, score=100.0 * ok, success=ok, invalid=False,
                              info=dict(kind="FINISH", pred=inner[:500], grader="MedAgentBench refsol (their eval.py)", counts=dict(self.n)))
        return self._invalid(a, MSG_INVALID, kind="other")

    def admissible_actions(self):
        return list(SIGNATURES)

    def ground_truth_facts(self):
        return {}

    def action_type(self, action):
        v = parse(action)[0]
        return v if v else "other"

    def close(self):
        pass


def make_env(env_mode=NAME):
    return MedAgentEnv(**ENV_MODES.get(env_mode, {}))


YN = [("ANS", "Does this response contain the value or information the task asks for?", "has needed info"),
      ("ERR", "Is this response empty or an error?", "empty/error"),
      ("SUBJ", "Is this response about the task's patient?", "task's patient")]
ERR_QID = "ERR"
AFF_RANK = "fixed"
AFF_QUESTION = None
N_AFF = None
_TIME_KEYS = ("effectiveDateTime", "issued", "authoredOn", "performedDateTime", "occurrenceDateTime", "onsetDateTime", "recordedDate")


def get_body(text):
    if not text or not text.startswith(GET_PREFIX):
        return None
    b = text[len(GET_PREFIX):]
    return b[:-len(GET_SUFFIX)] if b.endswith(GET_SUFFIX) else b


def parse_body(body):
    trunc = body.rstrip().endswith(TRUNC)
    if not trunc:
        try:
            obj = json.loads(body)
            return obj, (obj.get("entry") or []) if isinstance(obj, dict) else [], False
        except Exception:
            pass
    head = {}
    for k, pat in (("resourceType", r'"resourceType"\s*:\s*"(\w+)"'), ("total", r'"total"\s*:\s*(\d+)')):
        m = re.search(pat, body[:2000])
        if m:
            head[k] = int(m.group(1)) if k == "total" else m.group(1)
    entries = []
    m = re.search(r'"entry"\s*:\s*\[', body)
    if m:
        dec, i = json.JSONDecoder(), m.end()
        while True:
            while i < len(body) and body[i] in " \t\r\n,":
                i += 1
            if i >= len(body) or body[i] != "{":
                break
            try:
                e, i = dec.raw_decode(body, i)
            except ValueError:
                break
            entries.append(e)
    if '"next"' in body[:3000]:
        head["link"] = [{"relation": "next"}]
    return (head or None), entries, trunc


def _t(r):
    for k in _TIME_KEYS:
        if r.get(k):
            return str(r[k])
    for k in ("effectivePeriod", "performedPeriod"):
        if isinstance(r.get(k), dict) and r[k].get("start"):
            return str(r[k]["start"])
    return ""


def _tkey(s):
    try:
        d = _dt.datetime.fromisoformat(s.replace("Z", "+00:00"))
        if d.tzinfo is None:
            d = d.replace(tzinfo=_dt.timezone.utc)
        return d.timestamp()
    except Exception:
        return float("-inf")


def _cc(c):
    if not isinstance(c, dict):
        return ""
    cod = (c.get("coding") or [{}])[0] if isinstance(c.get("coding"), list) else {}
    cod = cod if isinstance(cod, dict) else {}
    code, disp, text = cod.get("code") or "", cod.get("display") or "", c.get("text") or ""
    name = text or disp
    return f"{code} {name}".strip() if code and name and name != code else (code or name)


def _val(r):
    q = r.get("valueQuantity")
    if isinstance(q, dict):
        return f"{q.get('value', '')} {q.get('unit') or q.get('code') or ''}".strip()
    for k in ("valueString", "valueInteger", "valueBoolean", "valueDateTime"):
        if k in r:
            return str(r[k])
    if isinstance(r.get("valueCodeableConcept"), dict):
        return _cc(r["valueCodeableConcept"])
    comps = [f"{_cc(c.get('code'))}={(c.get('valueQuantity') or {}).get('value', c.get('valueString', ''))}" for c in r.get("component") or []
             if isinstance(c, dict)]
    return ", ".join(comps[:3])


def item(r):
    rt, rid = r.get("resourceType", "?"), r.get("id", "?")
    t = _t(r)
    if rt == "Observation":
        f = [_cc(r.get("code")), _val(r), t]
    elif rt == "Patient":
        nm = (r.get("name") or [{}])[0]
        mrn = [i.get("value") for i in r.get("identifier") or [] if isinstance(i, dict) and i.get("value")]
        f = [" ".join((nm.get("given") or []) + [nm.get("family") or ""]).strip(), r.get("gender", ""), r.get("birthDate", ""),
             f"MRN {mrn[0]}" if mrn else ""]
    elif rt == "MedicationRequest":
        di = (r.get("dosageInstruction") or [{}])[0] if isinstance(r.get("dosageInstruction"), list) else {}
        dq = ((di.get("doseAndRate") or [{}])[0] or {}).get("doseQuantity") or {} if isinstance(di, dict) else {}
        route = di.get("route") if isinstance(di, dict) else None
        route = route.get("text", "") if isinstance(route, dict) else (route or "")
        f = [_cc(r.get("medicationCodeableConcept")), r.get("status", ""), f"{dq.get('value', '')} {dq.get('unit', '')}".strip(), route, t]
    elif rt in ("Condition", "Procedure", "ServiceRequest"):
        cs = r.get("clinicalStatus")
        f = [_cc(r.get("code")), _cc(cs) if isinstance(cs, dict) else (r.get("status") or ""), t]
    else:
        f = [_cc(r.get("code")), r.get("status", ""), t]
    return f"{rt}/{rid} " + " ".join(x for x in f if x)


def card_parts(ep, o):
    body = get_body(o.get("text") or "")
    if body is None:
        t = o.get("text") or ""
        if t.startswith("Error in sending the GET request"):
            return "GET error", []
        return "", []
    obj, entries, trunc = parse_body(body)
    res = [e.get("resource") for e in entries if isinstance(e, dict) and isinstance(e.get("resource"), dict)]
    src = o.get("source") or ""
    m = re.search(r"/fhir/+(\w+)", src)
    rtype = (res[0].get("resourceType") if res else None) or (m.group(1) if m else "resource")
    if isinstance(obj, dict) and obj.get("resourceType") not in (None, "Bundle"):
        res = [obj]
        fields = f"{obj['resourceType']} resource" + ("" if obj["resourceType"] != "OperationOutcome" else " (error)")
    else:
        total = obj.get("total") if isinstance(obj, dict) else None
        fields = f"{rtype} bundle: {len(res)} entries" + (f" of {total}" if isinstance(total, int) and total != len(res) else "")
        ts = sorted(t for t in (_t(r) for r in res) if t)
        if ts:
            fields += f"; dates {ts[0][:10]}..{ts[-1][:10]}"
        if isinstance(obj, dict) and any(isinstance(l, dict) and l.get("relation") == "next" for l in obj.get("link") or []):
            fields += "; next page"
    if trunc:
        fields += "; truncated"
    order = sorted(range(len(res)), key=lambda i: (-_tkey(_t(res[i])), i))
    return fields, [item(res[i]) for i in order]


def reader_text(ep, o):
    case = getattr(getattr(ep, "env", None), "case", None) or {}
    ctx = (case.get("context") or "").strip()
    return (f"(Task context: {ctx})\n" if ctx else "") + (o.get("text") or "")


EX_OBS0 = ("[The prompt above the context: the GET / POST / FINISH formats and the JSON list of FHIR functions, omitted in this example.] "
           "Note that you should use {api_base} as the api_base.\nContext: {context}\nQuestion: {question}")
_EX1_Q = "Which medications does patient S0000001 currently take?"
_EX1_JSON = json.dumps({"resourceType": "Bundle", "type": "searchset", "total": 2, "entry": [
    {"fullUrl": f"{FHIR_BASE}MedicationRequest/900001", "resource": {
        "resourceType": "MedicationRequest", "id": "900001", "status": "active", "intent": "order",
        "medicationCodeableConcept": {"text": "LISINOPRIL 10 MG PO TABS"}, "subject": {"reference": "Patient/S0000001"},
        "authoredOn": "2023-10-02T08:00:00+00:00",
        "dosageInstruction": [{"route": {"text": "Oral"}, "doseAndRate": [{"doseQuantity": {"value": 10, "unit": "mg"}}]}]},
     "search": {"mode": "match"}},
    {"fullUrl": f"{FHIR_BASE}MedicationRequest/900002", "resource": {
        "resourceType": "MedicationRequest", "id": "900002", "status": "active", "intent": "order",
        "medicationCodeableConcept": {"text": "ATORVASTATIN 40 MG PO TABS"}, "subject": {"reference": "Patient/S0000001"},
        "authoredOn": "2023-06-14T08:00:00+00:00",
        "dosageInstruction": [{"route": {"text": "Oral"}, "doseAndRate": [{"doseQuantity": {"value": 40, "unit": "mg"}}]}]},
     "search": {"mode": "match"}}]})
_EX2_Q = "Order a 2-view chest X-ray for patient S0000002."
_EX2_CTX = "It's 2023-11-13T10:15:00+00:00 now. The LOINC code for a 2-view chest X-ray is 36643-5."
_EX2_POST = json.dumps({"resourceType": "ServiceRequest", "code": {"coding": [{"system": "http://loinc.org", "code": "36643-5",
                                                                                 "display": "XR Chest 2 Views"}]},
                        "authoredOn": "2023-11-13T10:15:00+00:00", "status": "active", "intent": "order", "priority": "stat",
                        "subject": {"reference": "Patient/S0000002"}})
EXAMPLES = [
    (_EX1_Q, EX_OBS0.format(api_base=FHIR_BASE, context="It's 2023-11-13T10:15:00+00:00 now.", question=_EX1_Q), [
        ("I need the patient's active medication orders, so I search MedicationRequest by patient and status.",
         f"GET {FHIR_BASE}MedicationRequest?patient=S0000001&status=active", f"{GET_PREFIX}{_EX1_JSON}{GET_SUFFIX}"),
        ("There are two active orders: lisinopril and atorvastatin.", 'FINISH(["LISINOPRIL 10 MG PO TABS", "ATORVASTATIN 40 MG PO TABS"])', None)]),
    (_EX2_Q, EX_OBS0.format(api_base=FHIR_BASE, context=_EX2_CTX, question=_EX2_Q), [
        ("I place the order as a ServiceRequest for this patient, authored now.", f"POST {FHIR_BASE}ServiceRequest {_EX2_POST}", POST_OK),
        ("The order is placed and no value was asked for, so I finish with an empty list.", "FINISH([])", None)]),
]
EXEMPLARS = "\n\n".join(f"Example {i + 1}:\n" + P.render_transcript(g, o, steps) for i, (g, o, steps) in enumerate(EXAMPLES))
