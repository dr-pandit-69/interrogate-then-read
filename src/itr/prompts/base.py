import json, os, re
from itr.common import DATA

SYSTEM_PROMPT = """You are an agent acting in a text environment. At each step write one short Thought, then exactly one Action.
Valid actions: {action_grammar}
Observations may be shown as CARDS instead of full text. A card looks like
[obs N | source action | length | header] followed by typed answers with probabilities,
e.g. "target here: yes .91". The answers come from a small model and can be wrong.
If you need the full text of observation N, use the action: read(N).
Optionally, after your action, add "Ask:" and up to two yes/no questions you want answered about the next observation.
Format:
Thought: <one or two sentences>
Action: <one action>
Ask: <optional questions>"""

ACTION_GRAMMAR = {
    "alfworld": ("go to <receptacle>, open <receptacle>, close <receptacle>, take <object> from <receptacle>, "
                 "move <object> to <receptacle>, use <object>, examine <object or receptacle>, clean <object> with <receptacle>, "
                 "heat <object> with <receptacle>, cool <object> with <receptacle>, inventory, look"),
    "scienceworld": ("look around, look at <obj>, look in <obj>, read <obj>, open <obj>, close <obj>, activate <obj>, deactivate <obj>, "
                     "connect <obj> to <obj>, disconnect <obj>, use <obj> [on <obj>], go to <location>, teleport to <location>, "
                     "pick up <obj>, put down <obj>, move <obj> to <obj>, pour <obj> into <obj>, dunk <obj> into <obj>, mix <obj>, "
                     "eat <obj>, flush <obj>, focus on <obj>, wait, wait1, inventory, task"),
    "webshop": "search[<query>], click[<button, product id or option exactly as shown in brackets>]",
}

GOAL_ENTITY_PROMPT = ("Task: {goal}\nList up to three objects, substances, locations or product attributes the task depends on. "
                      "Answer with a comma-separated list and nothing else.")

SUMMARIZER_PROMPT = ("Task: {goal}\nLast action: {a}\nObservation:\n{o}\nSummarize the observation in at most {k} tokens. "
                     "Keep every fact that could matter for the next action: objects, locations, states, numbers, errors.\nSummary:")

SUMMARIZER_PROMPT_REVIEW = ("Task: {goal}\nLast action: {a}\nObservation:\n{o}\nSummarize the observation in at most {k} tokens for the next "
                            "action. Copy verbatim every product id, title, price, option type and value, and button; list the options already "
                            "selected; keep any error message.\nSummary:")

GENERIC_THOUGHT = "I continue with my plan."


def system_prompt(env_name):
    return SYSTEM_PROMPT.format(action_grammar=ACTION_GRAMMAR[env_name])


def render_transcript(goal, obs0, steps):
    out = [f"Task: {goal}", f"Observation: {obs0}"]
    for th, act, ob in steps:
        out.append(f"Thought: {th}\nAction: {act}")
        if ob is not None:
            out.append(f"Observation: {ob}")
    return "\n".join(out)


ALF_PREFIXES = {"pick_and_place": "put", "pick_clean_then_place": "clean", "pick_heat_then_place": "heat",
                "pick_cool_then_place": "cool", "look_at_obj": "examine", "pick_two_obj": "puttwo"}


def _convert_react_alfworld(text):
    lines = text.strip("\n").split("\n")
    i = 0
    head = []
    while i < len(lines) and not lines[i].startswith("> "):
        head.append(lines[i]); i += 1
    goal_line = [h for h in head if h.startswith("Your task is to:")]
    goal = goal_line[0][len("Your task is to:"):].strip() if goal_line else ""
    obs0 = "\n".join(h for h in head if not h.startswith("Your task is to:")).strip()
    steps, pending = [], []
    while i < len(lines):
        ln = lines[i]
        if ln.startswith("> think:"):
            pending.append(ln[len("> think:"):].strip()); i += 1
            if i < len(lines) and lines[i].strip() == "OK.":
                i += 1
            continue
        if ln.startswith("> "):
            act = ln[2:].strip(); i += 1
            ob = []
            while i < len(lines) and not lines[i].startswith("> "):
                ob.append(lines[i]); i += 1
            th = " ".join(pending) if pending else GENERIC_THOUGHT
            pending = []
            ob = "\n".join(ob).strip()
            act = re.sub(r"^put (.+?) in/on (.+)$", r"move \1 to \2", act)
            ob = re.sub(r"^You put the (.+?) in/on the (.+?)\.$", r"You move the \1 to the \2.", ob)
            steps.append((th, act, ob))
            continue
        i += 1
    return goal, obs0, steps


def alfworld_exemplars(task_type):
    d = json.load(open(os.path.join(DATA, "react", "alfworld_3prompts.json")))
    pref = ALF_PREFIXES[task_type]
    parts = []
    for k, key in enumerate([f"react_{pref}_1", f"react_{pref}_0"]):
        goal, obs0, steps = _convert_react_alfworld(d[key])
        parts.append(f"Example {k + 1}:\n" + render_transcript(goal, obs0, steps))
    return "\n\n".join(parts)


WEBSHOP_REACT_PROMPT1 = """Webshop 
Instruction:  
i would like a 3 ounce bottle of bright citrus deodorant for sensitive skin, and price lower than 50.00 dollars 
[Search]  

Action: search[3 ounce bright citrus deodorant sensitive skin]
Observation: 
[Back to Search] 
Page 1 (Total results: 50) 
[Next >] 
[B078GWRC1J] 
Bright Citrus Deodorant by Earth Mama | Natural and Safe for Sensitive Skin, Pregnancy and Breastfeeding, Contains Organic Calendula 3-Ounce 
$10.99 
[B078GTKVXY] 
Ginger Fresh Deodorant by Earth Mama | Natural and Safe for Sensitive Skin, Pregnancy and Breastfeeding, Contains Organic Calendula 3-Ounce 
$10.99 
[B08KBVJ4XN] 
Barrel and Oak - Aluminum-Free Deodorant, Deodorant for Men, Essential Oil-Based Scent, 24-Hour Odor Protection, Cedar & Patchouli Blend, Gentle on Sensitive Skin (Mountain Sage, 2.7 oz, 2-Pack) 
$15.95  

Action: think[B078GWRC1J and B078GTKVXY are bright citrus deodorant less then 50 dollars. I can check B078GWRC1J first.]
Observation: OK.

Action: click[B078GWRC1J]
Observation: 
[Back to Search] 
[< Prev] 
scent [assorted scents][bright citrus][calming lavender][ginger fresh][simply non-scents]
size [travel set (4-pack)][3 ounce (pack of 1)][3-ounce (2-pack)]
Bright Citrus Deodorant by Earth Mama | Natural and Safe for Sensitive Skin, Pregnancy and Breastfeeding, Contains Organic Calendula 3-Ounce 
Price: $10.99 
Rating: N.A. 
[Description] 
[Features] 
[Reviews] 
[Buy Now]  

Action: think[For 3 ounce bottle of bright citrus deodorant for sensitive skin, the item has options 'bright citrus' and '3 ounce (pack of 1)' and seems good to buy.]
Observation: OK.

Action: click[bright citrus]
Observation: You have clicked bright citrus. 

Action: click[3 ounce (pack of 1)]
Observation: You have clicked 3 ounce (pack of 1). 

Action: click[Buy Now]
"""


def _convert_react_webshop(text):
    blocks = text.split("\n\nAction: ")
    head = blocks[0]
    goal = head.split("Instruction:")[1].split("[Search]")[0].strip()
    obs0 = head.strip()
    steps, pending = [], []
    for b in blocks[1:]:
        if "\nObservation:" in b:
            act, ob = b.split("\nObservation:", 1)
        else:
            act, ob = b, None
        act = act.strip()
        if act.startswith("think["):
            pending.append(act[6:-1].strip())
            continue
        th = " ".join(pending) if pending else GENERIC_THOUGHT
        pending = []
        steps.append((th, act, ob.strip("\n").rstrip() if ob is not None else None))
    return goal, obs0, steps


def webshop_exemplar():
    goal, obs0, steps = _convert_react_webshop(WEBSHOP_REACT_PROMPT1)
    return "Example 1:\n" + render_transcript(goal, obs0, steps)


def sciworld_thought(action):
    a = action.strip()
    rules = [
        (r"^look around$", "I look around to see what is here."),
        (r"^(go|teleport) to (.+)$", "I need to go to the {1}."),
        (r"^open (door to )?(.+)$", "I open the {1} to get access."),
        (r"^pick up (.+)$", "I need the {0}, so I pick it up."),
        (r"^focus on (.+)$", "The {0} is what the task is about, so I focus on it."),
        (r"^(move|put) (.+) (to|in|into) (.+)$", "I move the {1} to the {3}."),
        (r"^pour (.+) (in|into) (.+)$", "I pour the {0} into the {2}."),
        (r"^activate (.+)$", "I turn on the {0}."),
        (r"^deactivate (.+)$", "I turn off the {0}."),
        (r"^(wait|wait1)$", "I wait for the process to progress."),
        (r"^look at (.+)$", "I check the {0}."),
        (r"^look in (.+)$", "I check what is inside the {0}."),
        (r"^use (.+)$", "I use the {0}."),
        (r"^connect (.+)$", "I connect {0}."),
        (r"^mix (.+)$", "I mix the {0}."),
        (r"^read (.+)$", "I read the {0}."),
    ]
    for pat, tpl in rules:
        m = re.match(pat, a)
        if m:
            g = m.groups()
            try:
                return tpl.format(*g)
            except Exception:
                break
    return f"Next I {a}."


def sciworld_exemplar(goal, obs0, steps):
    return "Example 1:\n" + render_transcript(goal, obs0, [(sciworld_thought(a), a, o) for a, o in steps])
