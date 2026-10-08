import json, math, re, threading, time
import requests
from itr.common import ntok

ACTION_RE = re.compile(r"^\s*Action\s*:\s*(.*)$", re.I)
ASK_RE = re.compile(r"^\s*Ask\s*:\s*(.*)$", re.I)
THINK_RE = re.compile(r"<think>.*?</think>", re.S)

_local = threading.local()


def _session():
    if not hasattr(_local, "s"):
        s = requests.Session()
        a = requests.adapters.HTTPAdapter(pool_connections=4, pool_maxsize=16)
        s.mount("http://", a)
        _local.s = s
    return _local.s


def post(url, payload, timeout=600, retries=4, max_wait=900):
    last, t0, i = None, time.time(), 0
    while True:
        try:
            r = _session().post(url, json=payload, timeout=timeout)
            if r.status_code == 200:
                return r.json()
            last = RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
            if r.status_code in (400, 422) or i + 1 >= retries:
                break
        except (requests.ConnectionError, requests.Timeout) as e:
            last = e
            if time.time() - t0 > max_wait:
                break
        except Exception as e:
            last = e
            if i + 1 >= retries:
                break
        i += 1
        time.sleep(min(30, 2 * i))
    raise RuntimeError(f"POST {url} failed: {last}")


def parse_reply(text):
    leak = "<think>" in (text or "")
    t = THINK_RE.sub("", text or "").replace("<think>", "").replace("</think>", "")
    lines = [ln for ln in t.split("\n")]
    action, asks, thought = None, [], ""
    for ln in lines:
        m = ACTION_RE.match(ln)
        if m:
            action = m.group(1).strip()
    for ln in lines:
        m = ASK_RE.match(ln)
        if m:
            asks = [q.strip() for q in re.split(r";|\?\s+", m.group(1)) if q.strip()][:2]
    for ln in lines:
        if ln.strip().lower().startswith("thought"):
            thought = ln.split(":", 1)[1].strip() if ":" in ln else ln.strip()
            break
    parse_fail = action is None
    if action is None:
        ne = [ln.strip() for ln in lines if ln.strip()]
        action = ne[-1] if ne else ""
        if action.lower().startswith("thought"):
            action = action.split(":", 1)[-1].strip()
    action = action.strip().strip("`").strip()
    if action.lower().startswith("action:"):
        action = action[7:].strip()
    return thought, action, asks, leak, parse_fail


def action_logprob(text, lp_content, action):
    if not lp_content or not action:
        return None, None
    toks = [c.get("token", "") for c in lp_content]
    lps = [c.get("logprob", 0.0) for c in lp_content]
    full = "".join(toks)
    i = full.rfind(action)
    if i < 0:
        return None, None
    j = i + len(action)
    pos, s, n = 0, 0.0, 0
    for tk, lp in zip(toks, lps):
        a, b = pos, pos + len(tk)
        if b > i and a < j:
            s += lp; n += 1
        pos = b
    return (s, s / n) if n else (None, None)


_ENT_BAD = {"is", "are", "was", "were", "be", "not", "no", "none", "exists", "exist", "before", "after", "than", "lower", "higher",
            "under", "over", "below", "above", "price", "prices", "dollar", "dollars", "cost", "budget", "task", "your", "should",
            "must", "will", "can", "which", "that", "this", "it", "its", "if", "when", "then", "first"}


def clean_entities(ents):
    out = []
    for e in ents:
        e = re.sub(r"^(the|a|an|some|any)\s+", "", e.strip().lower()).strip(" .:;\"'*-")
        w = e.split()
        if not w or len(w) > 5 or len(e) > 40 or "$" in e or any(x in _ENT_BAD for x in w) or e in out:
            continue
        out.append(e)
    return out[:3]


class AgentClient:
    def __init__(self, base_url, model="agent", max_tokens=128, stream=False, merge_system=False, no_template_kwargs=False):
        self.url = base_url.rstrip("/") + "/v1/chat/completions"
        self.model = model
        self.max_tokens = max_tokens
        self.stream = stream
        self.merge_system = merge_system
        self.no_template_kwargs = no_template_kwargs

    def chat(self, messages, max_tokens=None, stop=("\nObservation",), logprobs=True, extra=None):
        if self.merge_system and messages and messages[0].get("role") == "system":
            sysm, rest = messages[0], list(messages[1:])
            i = next((k for k, m in enumerate(rest) if m.get("role") == "user"), None)
            if i is None:
                rest.insert(0, {"role": "user", "content": sysm["content"]})
            else:
                rest[i] = dict(rest[i], content=sysm["content"] + "\n\n" + (rest[i].get("content") or ""))
            messages = rest
        payload = dict(model=self.model, messages=messages, temperature=0.0, max_tokens=max_tokens or self.max_tokens,
                       stop=list(stop) if stop else None, logprobs=logprobs, top_logprobs=1 if logprobs else None,
                       chat_template_kwargs={"enable_thinking": False}, seed=0)
        if extra:
            payload.update(extra)
        if self.no_template_kwargs:
            payload.pop("chat_template_kwargs", None)
        t0 = time.perf_counter()
        if self.stream:
            return self._chat_stream(payload, t0)
        r = post(self.url, payload)
        dt = time.perf_counter() - t0
        ch = r["choices"][0]
        u = r.get("usage") or {}
        det = u.get("prompt_tokens_details") or {}
        return dict(text=ch["message"].get("content") or "", finish=ch.get("finish_reason"),
                    prompt_tokens=u.get("prompt_tokens", 0), cached_tokens=det.get("cached_tokens") or 0,
                    completion_tokens=u.get("completion_tokens", 0), latency=dt, ttft=None,
                    logprobs=(ch.get("logprobs") or {}).get("content"))

    def _chat_stream(self, payload, t0):
        payload = dict(payload, stream=True, stream_options={"include_usage": True})
        r = _session().post(self.url, json=payload, timeout=600, stream=True)
        r.raise_for_status()
        text, ttft, lps, usage, finish = [], None, [], {}, None
        for line in r.iter_lines():
            if not line or not line.startswith(b"data: "):
                continue
            d = line[6:]
            if d == b"[DONE]":
                break
            j = json.loads(d)
            if j.get("usage"):
                usage = j["usage"]
            for ch in j.get("choices", []):
                delta = ch.get("delta", {}).get("content")
                if delta:
                    if ttft is None:
                        ttft = time.perf_counter() - t0
                    text.append(delta)
                if ch.get("logprobs") and ch["logprobs"].get("content"):
                    lps += ch["logprobs"]["content"]
                if ch.get("finish_reason"):
                    finish = ch["finish_reason"]
        dt = time.perf_counter() - t0
        det = usage.get("prompt_tokens_details") or {}
        return dict(text="".join(text), finish=finish, prompt_tokens=usage.get("prompt_tokens", 0),
                    cached_tokens=det.get("cached_tokens") or 0, completion_tokens=usage.get("completion_tokens", 0),
                    latency=dt, ttft=ttft, logprobs=lps)

    def goal_entities(self, goal, prompt_tpl):
        r = self.chat([{"role": "user", "content": prompt_tpl.format(goal=goal)}], max_tokens=48, stop=None, logprobs=False)
        txt = THINK_RE.sub("", r["text"]).strip().split("\n")[0]
        ents = [e.strip().strip(".").strip('"').strip("'").lower() for e in re.split(r",|;", txt)]
        return clean_entities(ents), r

    SELF_SYS = ("You answer questions about an observation from a text environment. For each question reply with the number "
                "of the correct option in brackets.")
    SELF_BLOCK = 528

    def self_read(self, state, questions, executor=None, block=None):
        from itr.common import agent_tokenizer
        tok = agent_tokenizer()
        block = self.SELF_BLOCK if block is None else block
        qtxt = []
        for k, q in enumerate(questions):
            opts = " ".join(f"[{i + 1}] {o}" for i, o in enumerate(q["options"]))
            qtxt.append(f"Q{k + 1}: {q['text']}\nOptions: {opts}")
        user = f"{state}\n\nQuestions:\n" + "\n".join(qtxt)
        base = list(self.tokenize([{"role": "system", "content": self.SELF_SYS}, {"role": "user", "content": user}]))
        n_base, pad = len(base), 0
        end_id = tok.token_to_id("<|im_end|>")
        if block and end_id in base:
            pad = (-len(base)) % block
            if pad:
                nl_id = tok.encode("\n", add_special_tokens=False).ids[0]
                i = len(base) - 1 - base[::-1].index(end_id)
                base = base[:i] + [nl_id] * pad + base[i:]
        sfx = [tok.encode(f"Q{k + 1}: [", add_special_tokens=False).ids for k in range(len(questions))]
        url = self.url.replace("/chat/completions", "/completions")

        def one(k):
            t0 = time.perf_counter()
            r = post(url, dict(model=self.model, prompt=base + sfx[k], max_tokens=1, temperature=0.0, logprobs=20))
            return r, time.perf_counter() - t0
        res = [one(0)]
        if len(questions) > 1:
            if executor is not None:
                res += list(executor.map(one, range(1, len(questions))))
            else:
                res += [one(k) for k in range(1, len(questions))]
        digit = {}
        for d in range(1, 10):
            e = tok.encode(str(d), add_special_tokens=False).ids
            if len(e) == 1:
                digit[tok.decode(e).strip()] = d
        answers, flags = [], 0
        raw_p = raw_c = comp = misses = 0
        lat = 0.0
        full_hit = len(base) - len(base) % (block or self.SELF_BLOCK)
        for k, (q, (r, dt)) in enumerate(zip(questions, res)):
            u = r.get("usage") or {}
            c = (u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
            raw_p += u.get("prompt_tokens", 0); raw_c += c; comp += u.get("completion_tokens", 0); lat += dt
            misses += int(k > 0 and c < full_hit)
            top = ((r["choices"][0].get("logprobs") or {}).get("top_logprobs") or [{}])[0] or {}
            lp = {}
            for tk, v in top.items():
                d = digit.get(tk.strip())
                if d is not None and d <= len(q["options"]) and d not in lp:
                    lp[d] = v
            if not lp:
                probs = [1.0 / len(q["options"])] * len(q["options"]); flags += 1
            else:
                floor = min(top.values()) - 1.0
                v = [lp.get(i + 1, floor) for i in range(len(q["options"]))]
                mx = max(v); e = [math.exp(x - mx) for x in v]; ssum = sum(e)
                probs = [x / ssum for x in e]
                flags += int(len(lp) < len(q["options"]))
            answers.append({"id": q["id"], "probs": probs})
        slots = sum(len(x) for x in sfx)
        logical = n_base + slots
        unc = min(logical, max(slots, raw_p - raw_c - pad))
        usage = dict(prompt_tokens=logical, cached_tokens=logical - unc, completion_tokens=comp, latency=lat, calls=1,
                     requests=len(res), pad_tokens=pad, prompt_tokens_raw=raw_p, cached_tokens_raw=raw_c, cache_misses=misses)
        return answers, usage, flags

    def tokenize(self, messages):
        key = json.dumps(messages, sort_keys=True)
        cache = getattr(self, "_tok_cache", None)
        if cache is None:
            cache = self._tok_cache = {}
        if key in cache:
            return cache[key]
        r = post(self.url.replace("/v1/chat/completions", "/tokenize"),
                 dict(model=self.model, messages=messages, add_generation_prompt=True,
                      chat_template_kwargs={"enable_thinking": False}))
        ids = r["tokens"]
        if len(cache) > 2000:
            cache.clear()
        cache[key] = ids
        return ids


class SummarizerClient(AgentClient):
    def summarize(self, prompt, k):
        r = self.chat([{"role": "user", "content": prompt}], max_tokens=max(8, int(k)), stop=None, logprobs=False)
        return THINK_RE.sub("", r["text"]).strip(), r


class ReaderClient:
    def __init__(self, base_url, reader):
        self.url = base_url.rstrip("/") + "/answer"
        self.reader = reader

    def answer(self, state, questions, mode="packed"):
        items = [{"state": state, "questions": [{"id": q["id"], "type": q["type"], "text": q["text"], "options": q["options"],
                                                  "label": q.get("label"), "qid": q.get("qid")} for q in questions]}]
        t0 = time.perf_counter()
        r = post(self.url, {"reader": self.reader, "items": items, "mode": mode})
        res = r["results"][0]
        return res["answers"], dict(tokens=res.get("tokens", 0), flags=res.get("flags", 0), latency=time.perf_counter() - t0,
                                    compute_ms=r.get("compute_ms"))

    def answer_many(self, items, mode="packed"):
        r = post(self.url, {"reader": self.reader, "items": items, "mode": mode}, timeout=1800)
        return r["results"], r.get("compute_ms")
