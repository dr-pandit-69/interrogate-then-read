import json, os, sys, time
from huggingface_hub import snapshot_download, HfApi
api = HfApi()
SKIP = ["*.onnx", "onnx/*", "assets/*", "*.png", "*.svg", "eval/*.png", "pytorch_model.bin", "*.pt.bak"]
MODELS = sys.argv[1:]
out = os.path.join(os.environ["ITR"], "results", "model_revisions.json")
revs = json.load(open(out)) if os.path.exists(out) else {}
for repo in MODELS:
    t = time.time()
    for attempt in range(4):
        try:
            sha = api.model_info(repo).sha
            path = snapshot_download(repo, revision=sha, ignore_patterns=SKIP, max_workers=8)
            revs[repo] = {"sha": sha, "path": path, "downloaded_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
            print(f"OK {repo} sha={sha} in {time.time()-t:.0f}s", flush=True)
            break
        except Exception as e:
            print(f"RETRY {repo} attempt {attempt}: {type(e).__name__}: {str(e)[:200]}", flush=True)
            time.sleep(30 * (attempt + 1))
    else:
        print(f"FAILED {repo}", flush=True)
    cur = json.load(open(out)) if os.path.exists(out) else {}
    cur.update({k: v for k, v in revs.items() if k == repo})
    json.dump(cur, open(out, "w"), indent=1)
