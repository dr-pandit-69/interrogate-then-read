import json, os, random, sys
sys.path.insert(0, os.path.join(os.environ["ITR"], "src"))
os.environ.setdefault("JAVA_TOOL_OPTIONS", "-Xmx1g")
from scienceworld import ScienceWorldEnv
from itr.prompts import base as P
from itr.common import ntok
MAX_TOK = 3000
man = json.load(open(os.path.join(os.environ["ITR"], "data/manifests/manifests.json")))["scienceworld"]
used = set(man["train"]) | set(man["calib"]) | set(man["dev"]) | set(man["test"])
SIBLING = {"identify-life-stages-2": "identify-life-stages-1"}
env = ScienceWorldEnv("", envStepLimit=1000)
out = {}
for task in env.get_task_names():
    env.load(task, 0, "easy")
    cands = [v for v in env.get_variations_train() if f"{task}::{v}" not in used]
    if not cands:
        cands = [v for v in env.get_variations_dev() if f"{task}::{v}" not in used]
    if not cands:
        out[task] = dict(out[SIBLING[task]], sibling_of=SIBLING[task])
        print(f"{task:55s} uses the exemplar of {SIBLING[task]} (no unused train/dev variation)", flush=True)
        continue
    random.Random(31).shuffle(cands)
    best = None
    for v in cands[:8]:
        env.load(task, v, "easy", generateGoldPath=True)
        gold = env.get_gold_action_sequence()
        if best is None or len(gold) < len(best[1]):
            best = (v, gold)
    v, gold = best
    env.load(task, v, "easy", generateGoldPath=True)
    env.reset()
    goal = env.get_task_description().strip(); obs0 = env.look().strip()
    steps, score = [], 0
    for a in gold:
        o, r, d, info = env.step(a)
        if o.startswith("Ambiguous request"):
            o, r, d, info = env.step("0")
        steps.append((a, o.strip())); score = info["score"]
        if d:
            break
    text = P.sciworld_exemplar(goal, obs0, steps)
    cut = False
    while ntok(text) > MAX_TOK and len(steps) > 5:
        steps = steps[:-1]; cut = True
        text = P.sciworld_exemplar(goal, obs0, steps) + "\n(... the example continues until the task is complete.)"
    out[task] = dict(variation=v, gold_len=len(gold), steps_used=len(steps), score=score, cut=cut, tokens=ntok(text), text=text)
    print(f"{task:55s} var={v:4d} gold={len(gold):3d} used={len(steps):3d} score={score:4d} cut={cut} tok={out[task]['tokens']}", flush=True)
env.close()
os.makedirs(os.path.join(os.environ["ITR"], "configs"), exist_ok=True)
json.dump(out, open(os.path.join(os.environ["ITR"], "configs/sciworld_exemplars.json"), "w"), indent=1)
