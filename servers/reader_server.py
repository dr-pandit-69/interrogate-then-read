import argparse, asyncio, json, os, sys, threading, time, traceback
from concurrent.futures import ThreadPoolExecutor
import torch
from fastapi import FastAPI
from fastapi.responses import JSONResponse
import uvicorn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from readers import build_reader

app = FastAPI()
DEFAULT_MODE = "packed"
READERS = {}
EXEC = ThreadPoolExecutor(max_workers=1)
STATS = {"requests": 0, "items": 0, "busy_s": 0.0, "errors": 0, "flags": 0, "started": time.time()}


@app.get("/health")
def health():
    return {"ok": True, "readers": list(READERS), "stats": STATS,
            "mem_alloc_gb": torch.cuda.memory_allocated() / 2**30, "mem_reserved_gb": torch.cuda.memory_reserved() / 2**30,
            "max_reserved_gb": torch.cuda.max_memory_reserved() / 2**30}


def _run(reader, items, mode):
    t = time.perf_counter()
    res = READERS[reader].answer_batch(items, mode=mode)
    dt = time.perf_counter() - t
    STATS["busy_s"] += dt
    return res, dt


RAWGATE = {}


def _rawgate_scores(bench, items):
    tok, model = RAWGATE[bench]
    out = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, len(items), 16):
            b = items[i:i + 16]
            enc = tok([x["goal"] for x in b], [f"Previous action: {x['prev_action']}\nObservation: {x['obs']}" for x in b],
                      truncation="only_second", max_length=1024, padding=True, return_tensors="pt").to("cuda")
            out += torch.softmax(model(**enc).logits.float(), -1)[:, 1].tolist()
    return out


@app.post("/rawgate")
async def rawgate(req: dict):
    loop = asyncio.get_running_loop()
    scores = await loop.run_in_executor(EXEC, _rawgate_scores, req.get("benchmark"), req["items"])
    return {"scores": scores}


@app.post("/answer")
async def answer(req: dict):
    reader = req.get("reader") or next(iter(READERS))
    items = req["items"]
    mode = req.get("mode", DEFAULT_MODE)
    loop = asyncio.get_running_loop()
    t0 = time.perf_counter()
    try:
        res, dt = await loop.run_in_executor(EXEC, _run, reader, items, mode)
    except Exception as e:
        STATS["errors"] += 1
        return JSONResponse({"error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-2000:]}, status_code=500)
    STATS["requests"] += 1; STATS["items"] += len(items); STATS["flags"] += sum(r.get("flags", 0) for r in res)
    return {"results": res, "compute_ms": dt * 1000, "latency_ms": (time.perf_counter() - t0) * 1000, "reader": reader,
            "model": getattr(READERS[reader], "name", reader)}


def warmup(r):
    if not hasattr(r, "answer_batch_packed"):
        return
    base = "Goal: find the target.\nPrevious action: look\nObservation:\n"
    q = [dict(id="a", type="yesno", text="Is the target here?", options=["yes", "no"]),
         dict(id="b", type="choice", text="Which action next?", options=["go to a", "go to b", "look"]),
         dict(id="c", type="score", text="How relevant is this?", options=["1", "2", "3", "4", "5"])]
    for n in (5, 40, 90, 160, 260, 400, 600):
        st = base + " ".join(f"item{j} is on shelf {j % 7}." for j in range(n))
        for bs in (1, 2, 4, 8):
            r.answer_batch([dict(state=st, questions=q)] * bs, mode="packed")
    torch.cuda.synchronize()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--reader", action="append", default=[], help="name=path")
    ap.add_argument("--warmup", action="store_true")
    ap.add_argument("--eager", action="store_true", help="no CUDA graphs (small, stable memory footprint)")
    ap.add_argument("--rawgate", action="append", default=[], help="benchmark=path to a fine-tuned ModernBERT")
    a = ap.parse_args()
    for spec in a.reader:
        name, path = spec.split("=", 1)
        t = time.time()
        READERS[name] = build_reader(name, path, eager=a.eager)
        print(f"loaded {name} from {path} in {time.time() - t:.1f}s; reserved {torch.cuda.memory_reserved() / 2**30:.2f} GiB", flush=True)
        if a.warmup:
            t = time.time(); warmup(READERS[name]); print(f"warmup {name} {time.time() - t:.1f}s", flush=True)
    for spec in a.rawgate:
        bench, path = spec.split("=", 1)
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        RAWGATE[bench] = (AutoTokenizer.from_pretrained(path), AutoModelForSequenceClassification.from_pretrained(path).cuda().eval())
        print(f"loaded rawgate {bench} from {path}", flush=True)
    uvicorn.run(app, host="0.0.0.0", port=a.port, log_level="warning")
