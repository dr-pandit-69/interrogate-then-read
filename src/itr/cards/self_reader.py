import math, time
import string
from itr.agent import post

LABELS = list(string.ascii_uppercase) + list(string.ascii_lowercase)
SYS = ("You answer questions about an observation from a text environment. For each question reply with the letter of the correct option "
       "in brackets.")


def self_read_letters(agent, state, questions, executor=None, block=None):
    from itr.common import agent_tokenizer
    tok = agent_tokenizer()
    block = agent.SELF_BLOCK if block is None else block
    qtxt = []
    for k, q in enumerate(questions):
        opts = " ".join(f"[{LABELS[i]}] {o}" for i, o in enumerate(q["options"][:len(LABELS)]))
        qtxt.append(f"Q{k + 1}: {q['text']}\nOptions: {opts}")
    user = f"{state}\n\nQuestions:\n" + "\n".join(qtxt)
    base = list(agent.tokenize([{"role": "system", "content": SYS}, {"role": "user", "content": user}]))
    n_base, pad = len(base), 0
    end_id = tok.token_to_id("<|im_end|>")
    if block and end_id in base:
        pad = (-len(base)) % block
        if pad:
            nl_id = tok.encode("\n", add_special_tokens=False).ids[0]
            i = len(base) - 1 - base[::-1].index(end_id)
            base = base[:i] + [nl_id] * pad + base[i:]
    sfx = [tok.encode(f"Q{k + 1}: [", add_special_tokens=False).ids for k in range(len(questions))]
    url = agent.url.replace("/chat/completions", "/completions")

    def one(k):
        t0 = time.perf_counter()
        r = post(url, dict(model=agent.model, prompt=base + sfx[k], max_tokens=1, temperature=0.0, logprobs=20))
        return r, time.perf_counter() - t0
    res = [one(0)]
    if len(questions) > 1:
        res += list(executor.map(one, range(1, len(questions)))) if executor is not None else [one(k) for k in range(1, len(questions))]
    lab = {}
    for i, L in enumerate(LABELS):
        e = tok.encode(L, add_special_tokens=False).ids
        if len(e) == 1:
            lab[tok.decode(e).strip()] = i
    answers, flags = [], 0
    raw_p = raw_c = comp = misses = 0
    lat = 0.0
    full_hit = len(base) - len(base) % (block or agent.SELF_BLOCK)
    for k, (q, (r, dt)) in enumerate(zip(questions, res)):
        u = r.get("usage") or {}
        c = (u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
        raw_p += u.get("prompt_tokens", 0); raw_c += c; comp += u.get("completion_tokens", 0); lat += dt
        misses += int(k > 0 and c < full_hit)
        top = ((r["choices"][0].get("logprobs") or {}).get("top_logprobs") or [{}])[0] or {}
        n = min(len(q["options"]), len(LABELS))
        lp = {}
        for tk, v in top.items():
            i = lab.get(tk.strip())
            if i is not None and i < n and i not in lp:
                lp[i] = v
        if not lp:
            probs = [1.0 / len(q["options"])] * len(q["options"]); flags += 1
        else:
            floor = min(top.values()) - 1.0
            v = [lp.get(i, floor) for i in range(len(q["options"]))]
            mx = max(v); e = [math.exp(x - mx) for x in v]; s = sum(e)
            probs = [x / s for x in e]
            flags += int(len(lp) < n)
        answers.append({"id": q["id"], "probs": probs})
    slots = sum(len(x) for x in sfx)
    logical = n_base + slots
    unc = min(logical, max(slots, raw_p - raw_c - pad))
    usage = dict(prompt_tokens=logical, cached_tokens=logical - unc, completion_tokens=comp, latency=lat, calls=1, requests=len(res),
                 pad_tokens=pad, prompt_tokens_raw=raw_p, cached_tokens_raw=raw_c, cache_misses=misses)
    return answers, usage, flags


def book(ep, u):
    t = ep.tot
    t["selfreader_prompt_tokens"] += u["prompt_tokens"]; t["selfreader_cached_tokens"] += u["cached_tokens"]
    t["selfreader_calls"] += u["calls"]; t["selfreader_requests"] += u["requests"]
    t["selfreader_prompt_tokens_raw"] += u["prompt_tokens_raw"]; t["selfreader_cached_tokens_raw"] += u["cached_tokens_raw"]
    t["selfreader_pad_tokens"] += u["pad_tokens"]; t["selfreader_cache_misses"] += u["cache_misses"]
    t["prompt_tokens"] += u["prompt_tokens"]; t["cached_tokens"] += u["cached_tokens"]
    t["decode_tokens"] += u["completion_tokens"]; t["agent_calls"] += u["calls"]


class SelfReaderClient:
    def __init__(self, ep):
        self.ep = ep

    def answer(self, state, questions):
        ep = self.ep
        ans, u, flags = self_read_letters(ep.rt.agent, state, questions, executor=ep.rt.pool)
        book(ep, u)
        return ans, dict(reader="self", tokens=0, self_tokens=u["prompt_tokens"], uncached=u["prompt_tokens"] - u["cached_tokens"], latency=u["latency"],
                         flags=flags, requests=u["requests"])
