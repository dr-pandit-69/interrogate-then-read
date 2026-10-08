import json, os, random
from itr.common import ITR
from itr.analysis.compare import load_eps
from itr.analysis.observations import ITR_RUNS


def clip(s, n=400):
    s = (s or "").replace("\n", " / ")
    return s if len(s) <= n else s[:n] + " …"


def trace(steps, n=10):
    out = []
    for s in steps[:n]:
        if s.get("action") is None and not s.get("obs_text"):
            continue
        view = s.get("view") or ""
        obs = s.get("card") if view == "card" and s.get("card") else s.get("obs_text")
        out.append(f"  - t={s.get('t')} [{view or 'full'}{'/' + s['decision'] if s.get('decision') else ''}] obs: {clip(obs, 220)}")
        if s.get("action"):
            out.append(f"    action: `{clip(s['action'], 160)}`" + (f" (repair {s['repair'].get('rung')})" if isinstance(s.get("repair"), dict) else ""))
    return out


def main():
    A = json.load(open(os.path.join(ITR, "results/extended", "analyses.json")))
    L = ["# extended examples (ITR test seed 0 vs Full seed 0)", "", "Cards shown verbatim as the agent saw them. Traces are compact: per step the "
         "observation as shown (card or full text, clipped) and the action. Rescued = ITR succeeds where Full fails; harmed = the reverse "
         "(category from analyses.md section 6). Episodes were sampled with random.Random(2026).", ""]
    for st, (ir, fr) in ITR_RUNS.items():
        E, S = load_eps(ir, steps=True)
        EF, SF = load_eps(fr, steps=True)
        L += [f"## {st}", ""]
        rng = random.Random(2026)
        cards = [(eid, s) for eid, steps in sorted(S.items()) for s in steps if s.get("card") and s.get("decision") in ("skip", "read")]
        if cards:
            eid, s = rng.choice(cards)
            L += [f"**Card example** ({eid}, step {s.get('t')}, decision {s.get('decision')}; observation {s.get('L')} tokens, card {s.get('card_len')} tokens):", "",
                  "Task: " + clip(E[eid].get("goal"), 300), "", "Observation (start): " + clip(s.get("obs_text"), 500), "", "```", s["card"], "```", ""]
        h = A["harmed"].get(st, {})
        for kind in ("rescued", "harmed"):
            lst = list(h.get(kind, []))
            rng.shuffle(lst)
            L.append(f"**{kind.capitalize()}** ({len(h.get(kind, []))} in total; 3 shown)")
            L.append("")
            for x in lst[:3]:
                eid = x["episode"]
                L.append(f"- **{eid}**" + (f" - {x['category']}" if x.get("category") else "") + f": goal: {clip((E.get(eid) or EF.get(eid) or {}).get('goal'), 200)}")
                if eid in S:
                    L.append(f"  - ITR ({'success' if E[eid].get('success') else 'failure'}, {E[eid].get('steps')} steps, input {E[eid].get('prompt_tokens')} tokens):")
                    L += ["  " + ln for ln in trace(S[eid], 8)]
                if eid in SF:
                    L.append(f"  - Full ({'success' if EF[eid].get('success') else 'failure'}, {EF[eid].get('steps')} steps, input {EF[eid].get('prompt_tokens')} tokens):")
                    L += ["  " + ln for ln in trace(SF[eid], 6)]
            L.append("")
    open(os.path.join(ITR, "reports/extended", "examples.md"), "w").write("\n".join(L) + "\n")
    print("examples written")


if __name__ == "__main__":
    main()
