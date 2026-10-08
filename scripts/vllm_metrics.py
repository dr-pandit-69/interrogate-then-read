import json, sys, time, urllib.request
url, out = sys.argv[1], sys.argv[2]
iv = float(sys.argv[3]) if len(sys.argv) > 3 else 2.0
KEYS = {"vllm:kv_cache_usage_perc", "vllm:num_requests_running", "vllm:num_requests_waiting", "vllm:num_preemptions_total",
        "vllm:prompt_tokens_total", "vllm:generation_tokens_total", "vllm:prefix_cache_hits_total",
        "vllm:prefix_cache_queries_total", "vllm:request_success_total"}
with open(out, "a") as f:
    while True:
        rec = {"t": time.time(), "url": url}
        try:
            txt = urllib.request.urlopen(url, timeout=5).read().decode()
            for line in txt.splitlines():
                if not line or line[0] == "#":
                    continue
                name = line.split("{")[0].split(" ")[0]
                if name in KEYS:
                    rec[name] = rec.get(name, 0.0) + float(line.rsplit(" ", 1)[1])
            rec["ok"] = True
        except Exception:
            rec["ok"] = False
        f.write(json.dumps(rec) + "\n"); f.flush()
        time.sleep(iv)
