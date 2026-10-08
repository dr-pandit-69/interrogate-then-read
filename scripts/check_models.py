import json, sys
from huggingface_hub import HfApi
api = HfApi()
repos = ["Qwen/Qwen3.5-9B","Qwen/Qwen3.5-4B","Qwen/Qwen3.5-2B","Qwen/Qwen3-8B","Qwen/Qwen3-4B","Qwen/Qwen3-1.7B",
 "Mapika/decider-2b","Mapika/decider-4b","internlm/Intern-Decision-4B","convaiinnovations/laya","jaredpalmer/kev-0.8b",
 "llm-semantic-router/Decision-1.0-Lux-9B","perplexity-ai/pplx-decider-v1-27b","answerdotai/ModernBERT-base"]
for r in repos:
    try:
        info = api.model_info(r, files_metadata=True)
        files = [(s.rfilename, s.size) for s in info.siblings]
        tot = sum((s or 0) for _, s in files)
        cfg = info.config or {}
        print(f"OK   {r} sha={info.sha[:10]} gated={info.gated} lib={info.library_name} tag={info.pipeline_tag} size={tot/1e9:.2f}GB arch={cfg.get('architectures')} mtype={cfg.get('model_type')}")
        print("     files:", [f for f,_ in files][:40])
    except Exception as e:
        print(f"FAIL {r}: {type(e).__name__}: {str(e)[:150]}")
