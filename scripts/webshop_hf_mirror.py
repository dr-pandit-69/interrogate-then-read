import os, shutil, hashlib, json
from huggingface_hub import hf_hub_download, HfApi
REPO = "YWZBrandon/webshop-data"
dst = os.path.join(os.environ["ITR"], "data/webshop/WebShop/data")
os.makedirs(dst, exist_ok=True)
info = HfApi().dataset_info(REPO, files_metadata=True)
meta = {s.rfilename: (s.size, s.lfs.sha256 if s.lfs else None) for s in info.siblings}
rec = {}
for fn in ["items_human_ins.json", "items_ins_v2_1000.json", "items_shuffle_1000.json", "items_ins_closed_loop.json", "items_shuffle.json"]:
    out = os.path.join(dst, fn)
    if os.path.exists(out) and os.path.getsize(out) == meta[fn][0]:
        print("have", fn); continue
    p = hf_hub_download(REPO, fn, repo_type="dataset", revision=info.sha)
    h = hashlib.sha256(open(p, "rb").read()).hexdigest() if os.path.getsize(p) < 1e9 else None
    shutil.copyfile(p, out + ".part"); os.replace(out + ".part", out)
    rec[fn] = dict(size=os.path.getsize(out), lfs_sha256=meta[fn][1], sha256_small=h)
    print("OK", fn, rec[fn], flush=True)
json.dump(dict(repo=REPO, revision=info.sha, files=rec), open(os.path.join(dst, "MIRROR_PROVENANCE.json"), "w"), indent=1)
