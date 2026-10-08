import glob, json, os, struct
ITR = os.environ["ITR"]
revs = json.load(open(os.path.join(ITR, "results/model_revisions.json")))


def count(path, exclude=()):
    tot = excl = 0
    for f in glob.glob(os.path.join(path, "**", "*.safetensors"), recursive=True):
        with open(f, "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            hdr = json.loads(fh.read(n))
        for k, v in hdr.items():
            if k == "__metadata__":
                continue
            c = 1
            for d in v["shape"]:
                c *= d
            if any(e in k for e in exclude):
                excl += c
            else:
                tot += c
    return tot, excl


out = {}
for repo, d in revs.items():
    ex = ("visual", "mtp") if repo.startswith("Qwen/Qwen3.5") or "Intern-Decision" in repo else ()
    t, e = count(d["path"], ex)
    out[repo] = dict(served_params=t, excluded_params=e)
    print(f"{repo:45s} served {t/1e9:7.3f}B  excluded {e/1e9:6.3f}B")
json.dump(out, open(os.path.join(ITR, "configs/model_params.json"), "w"), indent=1)
