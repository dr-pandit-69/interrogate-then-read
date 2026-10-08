import os, sys, time
ITR = "."
os.environ["HF_HOME"] = os.path.join(ITR, "hf_cache")
os.environ.pop("HF_TOKEN", None); os.environ.pop("HUGGING_FACE_HUB_TOKEN", None)
os.environ["HF_HUB_OFFLINE"] = "0"; os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
from huggingface_hub import snapshot_download

MODELS = ["internlm/Intern-Decision-4B", "jaredpalmer/kev-0.8b", "ibm-granite/granite-3.3-8b-instruct", "mistralai/Mistral-7B-Instruct-v0.3",
          "microsoft/Phi-4-mini-instruct"]
PAT = ["*.json", "*.safetensors", "*.model", "*.txt", "*.py", "*.jinja", "tokenizer*", "*.tiktoken"]
LOG = os.path.join(ITR, "logs", "download_agents.log")


def log(m):
    line = f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {m}"
    print(line, flush=True); open(LOG, "a").write(line + "\n")


for m in (sys.argv[1:] or MODELS):
    t0 = time.time()
    try:
        p = snapshot_download(m, allow_patterns=PAT, token=False, user_agent="ITR-research/1.0 (academic research)")
        sz = sum(os.path.getsize(os.path.join(dp, f)) for dp, _, fs in os.walk(p) for f in fs) / 2 ** 30
        log(f"OK {m} -> {p} ({sz:.1f} GiB, {time.time() - t0:.0f} s)")
    except Exception as e:
        log(f"FAILED {m}: {type(e).__name__}: {str(e)[:300]}")
