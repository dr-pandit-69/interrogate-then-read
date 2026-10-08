import re

PLAN_EXAMPLES = {
    "alfworld": ("Thought: An apple is likely in the fridge or on a dining table; I check fridge 1 first.\n"
                 "Plan: go to fridge 1 | open fridge 1 | go to diningtable 1\n"
                 "Expect: [1] Is the fridge 1 closed? = yes ; [2] Is there an apple in the fridge 1? = no"),
    "scienceworld": ("Thought: The kitchen is reached through the hallway; I go there and look around.\n"
                     "Plan: open door to hallway | go to hallway | open door to kitchen | go to kitchen | look around\n"
                     "Expect: [1] Is the door to the hallway open? = yes ; [2] Am I in the hallway? = yes ; [4] Am I in the kitchen? = yes"),
    "webshop": ("Thought: I search with the key attributes of the instruction.\n"
                "Plan: search[3 ounce bright citrus deodorant sensitive skin]\n"
                "Expect: [1] Do the results include a bright citrus deodorant under 50 dollars? = yes\n"
                "(later, on a matching item page)\n"
                "Thought: This item matches; I select the options from the instruction and buy it.\n"
                "Plan: click[bright citrus] | click[3 ounce (pack of 1)] | click[Buy Now]\n"
                "Expect: [1] Is the price below 50 dollars? = yes ; [2] Is the 3 ounce (pack of 1) option selected? = yes"),
}

PLAN_INSTRUCTION = (
    "\n\n[Plan mode] This time, instead of a single action, plan ahead. Answer in exactly this format:\n"
    "Thought: <one or two sentences>\n"
    "Plan: <action> | <action> | ... (1 to {k} valid actions in the order you will execute them; the first one is executed now; "
    "stop the plan before any action whose details you cannot know yet)\n"
    "Expect: [i] <yes/no question about the observation after plan action i> = yes|no ; ... (at most {m}; what you expect to "
    "observe if the plan works)\n"
    "Example:\n{example}")

SUFFIX_EXAMPLES = {
    "alfworld": ("Thought: An apple is likely in the fridge or on a dining table; I check fridge 1 first.\n"
                 "Action: go to fridge 1\n"
                 "Next: open fridge 1 | go to diningtable 1\n"
                 "Expect: [1] Is the fridge 1 closed? = yes ; [2] Is there an apple in the fridge 1? = no"),
    "scienceworld": ("Thought: The kitchen is reached through the hallway; I go there and look around.\n"
                     "Action: open door to hallway\n"
                     "Next: go to hallway | open door to kitchen | go to kitchen | look around\n"
                     "Expect: [1] Is the door to the hallway open? = yes ; [2] Am I in the hallway? = yes ; [4] Am I in the kitchen? = yes"),
    "webshop": ("Thought: This item matches; I select the options from the instruction and buy it.\n"
                "Action: click[bright citrus]\n"
                "Next: click[3 ounce (pack of 1)] | click[Buy Now]\n"
                "Expect: [1] Is the bright citrus option selected? = yes ; [2] Is the 3 ounce (pack of 1) option selected? = yes"),
}

SUFFIX_INSTRUCTION = (
    "\n\n[Plan mode] Answer in exactly this format:\n"
    "Thought: <one or two sentences>\n"
    "Action: <the one action to execute now>\n"
    "Next: <action> | <action> | ... (0 to {k1} further actions you will take after this one, in order; stop before any action "
    "whose details you cannot know yet; write 'Next: none' if you cannot plan further)\n"
    "Expect: [i] <yes/no question about the observation after action i (1 = the Action, 2 = the first Next action, ...)> = yes|no ; "
    "... (at most {m}; what you expect to observe if the plan works)\n"
    "Example:\n{example}")

PLAN_MAX_TOKENS = 256


def plan_instruction(bench, k=5, m=3, fmt="plan"):
    if fmt == "suffix":
        return SUFFIX_INSTRUCTION.format(k1=k - 1, m=m, example=SUFFIX_EXAMPLES[bench])
    return PLAN_INSTRUCTION.format(k=k, m=m, example=PLAN_EXAMPLES[bench])


def with_plan_instruction(messages, bench, k=5, m=3, fmt="plan"):
    msgs = [dict(x) for x in messages]
    for i in range(len(msgs) - 1, -1, -1):
        if msgs[i]["role"] == "user":
            msgs[i]["content"] = msgs[i]["content"] + plan_instruction(bench, k, m, fmt)
            break
    return msgs


_EXP_RE = re.compile(r"^(?:\[?\(?(\d)\)?\]?[:.)]?\s+)?(.*?\S)\s*[=:]\s*(yes|no)\W*$", re.I)


def parse_plan(text, k=5, m=3, fmt="plan"):
    thought, actions, expects, fallback = "", [], [], None
    nxt = None
    for ln in (text or "").splitlines():
        s = ln.strip()
        lo = s.lower()
        if lo.startswith("thought:") and not thought:
            thought = s.split(":", 1)[1].strip()
        elif lo.startswith("plan:") and not actions:
            actions = [a.strip().strip("`").strip() for a in s.split(":", 1)[1].split("|")]
            actions = [a for a in actions if a][:k]
        elif lo.startswith("expect:") and not expects:
            for item in s.split(":", 1)[1].split(";"):
                mm = _EXP_RE.match(item.strip())
                if mm and mm.group(2).strip():
                    q = mm.group(2).strip()
                    if not q.endswith("?"):
                        q += "?"
                    expects.append((int(mm.group(1)) if mm.group(1) else None, q, mm.group(3).lower()))
            expects = expects[:m]
        elif lo.startswith("action:") and fallback is None:
            fallback = s.split(":", 1)[1].strip().strip("`").strip()
        elif lo.startswith("next:") and nxt is None:
            nxt = [a.strip().strip("`").strip() for a in s.split(":", 1)[1].split("|")]
            nxt = [a for a in nxt if a and a.lower().rstrip(".") not in ("none", "n/a", "-")]
    if fmt == "suffix" and fallback:
        actions = [fallback] + (nxt or [])[: k - 1]
        return dict(thought=thought, actions=actions, expects=expects, parse_ok=True, fallback=False)
    if not actions and fallback:
        actions = [fallback]
    return dict(thought=thought, actions=actions, expects=expects, parse_ok=bool(actions), fallback=bool(fallback and len(actions) == 1))
