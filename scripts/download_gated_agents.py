import os, re, sys, time
ITR = "."
ENV_FILE = "~/agent-dataset/.env"
LOG = os.path.join(ITR, "logs", "download_gated_agents.log")
REPOS = ["meta-llama/Llama-3.1-8B-Instruct", "google/gemma-3-12b-it", "google/gemma-3-4b-it"]
PAT = ["*.json", "*.safetensors", "*.model", "*.txt", "*.jinja", "tokenizer*", "*.tiktoken"]
os.environ["HF_HOME"] = os.path.join(ITR, "hf_cache")
os.environ["HF_HUB_OFFLINE"] = "0"; os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
    os.environ.pop(k, None)
from huggingface_hub import snapshot_download

RED = re.compile(r"hf_[A-Za-z0-9]{8,}")


def log(m):
    m = RED.sub("hf_[REDACTED]", m)
    line = f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {m}"
    print(line, flush=True)
    open(LOG, "a").write(line + "\n")


def read_token():
    with open(ENV_FILE) as f:
        m = RED.search(f.read())
    return m.group(0) if m else None


tok = read_token()
if not tok:
    log("no hf_ token found in the .env file; gated downloads cannot run"); sys.exit(1)
for repo in (sys.argv[1:] or REPOS):
    t0 = time.time()
    try:
        p = snapshot_download(repo, allow_patterns=PAT, token=tok, user_agent="ITR-research/1.0 (academic research)")
        sz = sum(os.path.getsize(os.path.join(dp, f)) for dp, _, fs in os.walk(p) for f in fs) / 2 ** 30
        log(f"OK {repo} revision {os.path.basename(p)} -> {p} ({sz:.1f} GiB, {time.time() - t0:.0f} s)")
    except Exception as e:
        log(f"FAILED {repo}: {type(e).__name__}: {str(e)[:300]}")
del tok
