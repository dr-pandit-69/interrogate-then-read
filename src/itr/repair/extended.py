import difflib, re

FEVER_LABELS = ["SUPPORTS", "REFUTES", "NOT ENOUGH INFO"]
LABEL_SYN = {"SUPPORT": "SUPPORTS", "SUPPORTED": "SUPPORTS", "SUPPORTS": "SUPPORTS", "TRUE": "SUPPORTS", "REFUTE": "REFUTES", "REFUTED": "REFUTES",
             "REFUTES": "REFUTES", "FALSE": "REFUTES", "NOT ENOUGH INFO": "NOT ENOUGH INFO", "NOT ENOUGH INFORMATION": "NOT ENOUGH INFO", "NEI": "NOT ENOUGH INFO",
             "NOT ENOUGH EVIDENCE": "NOT ENOUGH INFO", "UNKNOWN": "NOT ENOUGH INFO", "INSUFFICIENT INFO": "NOT ENOUGH INFO"}
TOOLS = ["Calculate", "RetrieveAgenda", "RetrieveScirex", "LoadDB", "FilterDB", "GetValue", "LoadGraph", "NeighbourCheck", "NodeCheck", "EdgeCheck",
         "SQLInterpreter", "PythonInterpreter", "Finish"]
DBS = ["flights", "coffee", "airbnb", "yelp"]
GRAPHS = ["PaperNet", "AuthorNet"]
SIGNATURES = {"fever": ["search[<entity>]", "lookup[<keyword>]", "finish[SUPPORTS]", "finish[REFUTES]", "finish[NOT ENOUGH INFO]"],
              "hotpotqa": ["search[<entity>]", "lookup[<keyword>]", "finish[<answer>]"],
              "toolqa": ["Calculate[<formula>]", "RetrieveAgenda[<query>]", "RetrieveScirex[<query>]", "LoadDB[flights|coffee|airbnb|yelp]",
                         "FilterDB[<column><op><value>, ...]", "GetValue[<column>]", "LoadGraph[dblp]", "NeighbourCheck[<PaperNet|AuthorNet>, <node>]",
                         "NodeCheck[<PaperNet|AuthorNet>, <node>]", "EdgeCheck[<PaperNet|AuthorNet>, <node1>, <node2>]", "SQLInterpreter[<SQL>]",
                         "PythonInterpreter[<code setting ans>]", "Finish[<answer>]"]}
ACT_RE = re.compile(r"^\s*([A-Za-z_]+)\s*\[(.*)\]\s*$", re.S)


def parse(a):
    m = ACT_RE.match(a or "")
    return (m.group(1), m.group(2)) if m else (None, None)


def valid(bench, a, env=None):
    if bench in ("medagent",):
        from itr.benchmarks.registry import mod
        return bool(mod(bench).valid(a, env))
    t, arg = parse(a)
    if t is None:
        return False
    if bench == "fever":
        if t in ("search", "lookup"):
            return bool(arg.strip())
        return t == "finish" and re.sub(r"\s+", " ", arg.strip().upper()) in FEVER_LABELS
    if bench == "hotpotqa":
        return t in ("search", "lookup", "finish") and bool(arg.strip())
    if t not in TOOLS:
        return False
    a2 = arg.strip()
    if t == "LoadDB":
        return a2 in DBS
    if t == "LoadGraph":
        return a2 == "dblp"
    if t in ("NeighbourCheck", "NodeCheck"):
        p = a2.split(", ")
        return len(p) == 2 and p[0] in GRAPHS and bool(p[1])
    if t == "EdgeCheck":
        p = a2.split(", ")
        return len(p) == 3 and p[0] in GRAPHS and bool(p[1]) and bool(p[2])
    return bool(a2) or t == "Finish"


def r1(bench, a, env=None):
    if bench in ("medagent",):
        from itr.benchmarks.registry import mod
        x = mod(bench).r1(a, env)
        return x if x and x != (a or "").strip() and mod(bench).valid(x, env) else None
    t, arg = parse((a or "").strip().strip("`").strip())
    if t is None:
        return None
    if bench == "hotpotqa":
        tl = t.lower()
        x = f"{tl}[{arg.strip()}]" if tl in ("search", "lookup", "finish") else None
        return x if x and x != (a or "").strip() and valid(bench, x, env) else None
    if bench == "fever":
        tl = t.lower()
        if tl in ("search", "lookup"):
            x = f"{tl}[{arg.strip()}]"
        elif tl == "finish":
            lab = LABEL_SYN.get(re.sub(r"[^A-Z ]", "", arg.upper()).strip())
            x = f"finish[{lab}]" if lab else None
        else:
            x = None
    else:
        names = {n.lower(): n for n in TOOLS}
        n = names.get(t.lower()) or names.get(t.lower().replace("_", ""))
        x = f"{n}[{arg.strip()}]" if n else None
        if x and n in ("LoadDB", "LoadGraph"):
            x = f"{n}[{arg.strip().lower()}]"
    return x if x and x != (a or "").strip() and valid(bench, x, env) else None


def candidates(bench, a, env=None, k=8):
    if bench in ("medagent",):
        from itr.benchmarks.registry import mod
        m = mod(bench)
        return [x for x in dict.fromkeys(m.candidates(a, env) or []) if m.valid(x, env)][:k]
    t, arg = parse(a)
    if bench == "hotpotqa":
        return []
    if bench == "fever":
        return [f"finish[{l}]" for l in FEVER_LABELS] if (t or "").lower() == "finish" else []
    out = []
    if t is not None:
        close = difflib.get_close_matches(t, TOOLS, n=3, cutoff=0.4)
        out += [f"{n}[{arg.strip()}]" for n in close if valid(bench, f"{n}[{arg.strip()}]", env)]
        if t == "LoadDB" or "db" in t.lower():
            out += [f"LoadDB[{d}]" for d in DBS]
        if t == "LoadGraph" or "graph" in t.lower():
            out += ["LoadGraph[dblp]"]
        cols = getattr(env, "columns", None) or []
        if cols and t in ("GetValue", "FilterDB"):
            words = re.split(r"[=<>,\s]+", arg or "")
            close_cols = [c for w in words for c in difflib.get_close_matches(w, cols, n=2, cutoff=0.5)]
            if t == "GetValue":
                out += [f"GetValue[{c}]" for c in dict.fromkeys(close_cols)]
    return [x for x in dict.fromkeys(out) if valid(bench, x, env)][:k]


def is_terminal_extended(bench, a):
    if bench in ("medagent",):
        from itr.benchmarks.registry import mod
        return bool(mod(bench).is_terminal(a))
    t, _ = parse(a)
    return (t or "").lower() == "finish"
