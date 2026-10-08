import glob, hashlib, json, os, shutil, sys, time
ITR = os.environ["ITR"]
sys.path.insert(0, os.path.join(ITR, "src"))
from itr.prompts import base as P
from itr.run.worker import code_hash
F = os.path.join(ITR, "configs/frozen")
os.makedirs(F, exist_ok=True)
for src in ["src/itr/prompts/base.py", "src/itr/cards/questions.py", "src/itr/cards/base.py", "src/itr/canonical.py", "src/itr/gate/features.py",
            "src/itr/episodes/base.py", "src/itr/agent.py", "data/manifests/manifests.json", "configs/sciworld_exemplars.json",
            "configs/pilot_choices.json"]:
    shutil.copy(os.path.join(ITR, src), os.path.join(F, os.path.basename(src)))
ex = {f"alfworld:{k}": P.alfworld_exemplars(k) for k in P.ALF_PREFIXES}
ex["webshop"] = P.webshop_exemplar()
ex.update({f"scienceworld:{k}": v["text"] for k, v in json.load(open(os.path.join(ITR, "configs/sciworld_exemplars.json"))).items()})
json.dump(ex, open(os.path.join(F, "exemplars_rendered.json"), "w"), indent=1)
json.dump({b: P.system_prompt(b) for b in P.ACTION_GRAMMAR}, open(os.path.join(F, "system_prompts.json"), "w"), indent=1)
ch = json.load(open(os.path.join(ITR, "configs/pilot_choices.json")))
proto = dict(decoding=dict(temperature=0.0, max_tokens=128, stop=["\nObservation"], thinking=False, forced_action_completion_max_tokens=48),
             step_limits=dict(alfworld=50, scienceworld=ch.get("sciworld_step_limit", 60), webshop=15), read_cap=5,
             context_limit=32768, question_budget=12, k_g6=8, main_reader=ch.get("main_reader"), summ_k=ch.get("summ_k"),
             mask_w=ch.get("mask_w"), delta_points=2.0, harmful_skip_target=0.05, ltt=dict(alpha=0.05, delta=0.1),
             code_hash=code_hash(), frozen_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
json.dump(proto, open(os.path.join(F, "protocol.json"), "w"), indent=1)
lines = [f"- {proto['frozen_utc']} FROZEN protocol (configs/frozen/, code hash {proto['code_hash']}); SHA-256:"]
for p in sorted(glob.glob(os.path.join(F, "*"))):
    h = hashlib.sha256(open(p, "rb").read()).hexdigest()
    lines.append(f"    - {os.path.basename(p)}: {h}")
with open(os.path.join(ITR, "reports/DECISIONS_LOG.md"), "a") as f:
    f.write("\n".join(lines) + "\n")
print("\n".join(lines))
