import glob, json, os, sys, time
ITR = os.environ["ITR"]
ts = lambda x: time.mktime(time.strptime(x, "%Y-%m-%dT%H:%M:%SZ")) - time.timezone
runs = sys.argv[1:] or sorted(os.path.basename(os.path.dirname(p)) for p in glob.glob(os.path.join(ITR, "runs", "*", "manifest.json")))
win = {"A": [], "B": []}
for r in runs:
    try:
        m = json.load(open(os.path.join(ITR, "runs", r, "manifest.json")))
        if not m.get("finished") or os.path.exists(os.path.join(ITR, "runs", r, "system.jsonl")):
            continue
        agent = (m.get("servers") or {}).get("agent", "")
        g = "B" if ":28001" in agent else "A"
        win[g].append((ts(m["started"]), ts(m["finished"]) + 1, r))
    except Exception as e:
        print("skip", r, e)
for g, ws in win.items():
    if not ws:
        continue
    out = {r: open(os.path.join(ITR, "runs", r, "system.jsonl.tmp"), "w") for _, _, r in ws}
    lo, hi = min(w[0] for w in ws), max(w[1] for w in ws)
    for line in open(os.path.join(ITR, "logs", f"nvml_{g}.jsonl")):
        try:
            t = json.loads(line)["t"]
        except Exception:
            continue
        if lo <= t <= hi:
            for a, b, r in ws:
                if a <= t <= b:
                    out[r].write(line)
    for r, f in out.items():
        f.close()
        os.replace(os.path.join(ITR, "runs", r, "system.jsonl.tmp"), os.path.join(ITR, "runs", r, "system.jsonl"))
    print(g, len(ws), "runs written")
