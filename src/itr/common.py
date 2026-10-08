import gzip, hashlib, json, os, random, re, tempfile, threading, time
from contextlib import contextmanager

ITR = os.environ.get("ITR", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
RUNS = os.path.join(ITR, "runs")
DATA = os.path.join(ITR, "data")
RESULTS = os.path.join(ITR, "results")
CONFIGS = os.path.join(ITR, "configs")
HF_HOME = os.environ.get("HF_HOME", os.path.join(ITR, "hf_cache"))
AGENT_TOKENIZER_REPO = "Qwen/Qwen3.5-9B"


def utcnow():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def sha256_file(path, n=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(n)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def sha256_str(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def stable_seed(*parts):
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)


def atomic_write_bytes(path, data):
    d = os.path.dirname(path)
    os.makedirs(d, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=d, prefix=".tmp_")
    with os.fdopen(fd, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def atomic_write_json(path, obj, gz=False):
    data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
    if gz:
        data = gzip.compress(data, compresslevel=5)
    atomic_write_bytes(path, data)


def read_json(path):
    if path.endswith(".gz"):
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return json.load(f)
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def read_jsonl(path):
    op = gzip.open if path.endswith(".gz") else open
    out = []
    with op(path, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


_append_lock = threading.Lock()


def append_jsonl(path, obj):
    line = json.dumps(obj, ensure_ascii=False) + "\n"
    with _append_lock:
        with open(path, "a", encoding="utf-8") as f:
            f.write(line)
            f.flush()


_TOK = None
_TOK_LOCK = threading.Lock()


def agent_tokenizer():
    global _TOK
    if _TOK is None:
        with _TOK_LOCK:
            if _TOK is None:
                from tokenizers import Tokenizer
                from huggingface_hub import hf_hub_download
                p = hf_hub_download(AGENT_TOKENIZER_REPO, "tokenizer.json")
                _TOK = Tokenizer.from_file(p)
    return _TOK


_NTOK_CACHE = {}


def ntok(text):
    if not text:
        return 0
    v = _NTOK_CACHE.get(text)
    if v is None:
        v = len(agent_tokenizer().encode(text, add_special_tokens=False).ids)
        if len(_NTOK_CACHE) > 200000:
            _NTOK_CACHE.clear()
        _NTOK_CACHE[text] = v
    return v


def truncate_tokens(text, n):
    tok = agent_tokenizer()
    enc = tok.encode(text, add_special_tokens=False)
    if len(enc.ids) <= n:
        return text
    return tok.decode(enc.ids[:n])


class Timer:
    def __init__(self):
        self.t = {}

    @contextmanager
    def __call__(self, key):
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self.t[key] = self.t.get(key, 0.0) + (time.perf_counter() - t0)

    def add(self, key, dt):
        self.t[key] = self.t.get(key, 0.0) + dt


WORD_RE = re.compile(r"[a-z0-9]+")
STOP = set("a an the of to in on at for and or with from by is are was be this that it its your you i me my we our".split())


def content_words(s):
    return [w for w in WORD_RE.findall((s or "").lower()) if w not in STOP]


def ngrams(words, n=3):
    return {tuple(words[i:i + n]) for i in range(max(0, len(words) - n + 1))}


PAUSE_AGENT_A = os.path.join(ITR, "run", "PAUSE_AGENT_A")


def wait_if_paused(what=""):
    marker = os.path.join(ITR, "run", "paused", str(os.getpid()))
    while os.path.exists(PAUSE_AGENT_A):
        if not os.path.exists(marker):
            os.makedirs(os.path.dirname(marker), exist_ok=True)
            open(marker, "w").write(what)
        time.sleep(30)
    if os.path.exists(marker):
        os.remove(marker)
