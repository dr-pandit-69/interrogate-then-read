import json, math, os, sys, time
import torch

EPS = 1e-6


def _norm(p):
    p = [float(x) if (x is not None and math.isfinite(float(x))) else float("nan") for x in p]
    if any(math.isnan(x) for x in p) or sum(p) <= 0:
        return [1.0 / len(p)] * len(p), True
    s = sum(p)
    return [x / s for x in p], False


class DeciderReader:

    def __init__(self, path, device="cuda", use_graphs=True):
        self.use_graphs = use_graphs
        if path not in sys.path:
            sys.path.insert(0, path)
        import decider.engine as E
        d = list(E.Engine.__init__.__defaults__)
        d[4] = False
        E.Engine.__init__.__defaults__ = tuple(d)
        from decider.infer import Decider
        from decider import temperature as TT
        if not use_graphs:
            E.patch_conv()
        self.TT = TT
        self.d = Decider(path, device=device, use_graphs=use_graphs)
        self.name = self.d.name
        self.path = path

    def _spec(self, q):
        if q["type"] == "yesno":
            return {"type": "noul", "instructions": q["text"]}
        if q["type"] == "choice":
            return {"type": "choice", "instructions": q["text"], "criteria": list(q["options"])}
        if q["type"] == "score":
            return {"type": "score", "instructions": q["text"], "criteria": list(q["options"])}
        raise ValueError(q["type"])

    @torch.no_grad()
    def answer_one(self, state, questions):
        from decider.systemone import unique_tokens
        qs = {str(i): self._spec(q) for i, q in enumerate(questions)}
        rqs, index, items = self.d._system_one_items(state, qs, independent=True, max_state_tokens=32768)
        T = self.TT.for_items(self.d.T, self.d.T_by_type, items)
        layout = "schema_first" if self.d.schema_first else "state_first"
        flatp = self.d._system_one_probs(items, layout, 65536, T)
        out, flags = [], 0
        for (k, kind, s, n) in index:
            q = questions[int(k)]
            if kind == "iso":
                fit = [float(flatp[s + j][1]) for j in range(n)]
                p, bad = _norm(fit)
            else:
                row = flatp[s]
                if q["type"] == "yesno":
                    py = float(row[1]) / max(float(row[0]) + float(row[1]), EPS)
                    p = [py if o == "yes" else 1.0 - py for o in q["options"]]
                    p, bad = _norm(p)
                else:
                    p, bad = _norm(row[:len(q["options"])])
            flags += int(bad)
            out.append({"id": q["id"], "probs": p})
        return {"answers": out, "tokens": unique_tokens(items), "flags": flags}

    @torch.no_grad()
    def answer_batch_packed(self, items):
        from decider.systemone import unique_tokens
        built, metas = [], []
        for it in items:
            qs = {str(i): self._spec(q) for i, q in enumerate(it["questions"])}
            rqs, index, its = self.d._system_one_items(it["state"], qs, independent=False, max_state_tokens=32768)
            assert len(its) == 1
            built.append(its[0]); metas.append((index, it["questions"]))
        T = self.TT.for_items(self.d.T, self.d.T_by_type, built)
        probs = []
        long = [i for i, b in enumerate(built) if len(b["ids"]) > 2048]
        short = [i for i in range(len(built)) if i not in long]
        res = [None] * len(built)
        bs = 32 if self.d.eng is not None else 4
        for group in ([short[k:k + bs] for k in range(0, len(short), bs)] + [[i] for i in long]):
            if not group:
                continue
            Tg = T if not isinstance(T, list) else [T[i] for i in group]
            if self.d.eng is not None:
                out = self.d.eng.score_items([built[i] for i in group], temperature=Tg)
            else:
                from decider.model import collate
                its = [built[i] for i in group]
                b = collate(its, self.d.m.tok.pad_token_id)
                lg = self.d.m.slot_logits(*[b[k].to(self.d.dev) for k in ("input_ids", "attention_mask", "slot_idx", "slot_batch", "nopts")])
                pr = self.TT.scaled_softmax(lg, self.TT.slot_temperatures(Tg, its)).cpu()
                out, c = [], 0
                for it in its:
                    out.append(pr[c:c + len(it["slots"])]); c += len(it["slots"])
            for i, pr in zip(group, out):
                res[i] = pr
        if self.d.eng is None:
            torch.cuda.empty_cache()
        results = []
        for i, (index, questions) in enumerate(metas):
            flat = [p.tolist() for p in res[i]]
            out, flags = [], 0
            for (k, kind, s, n) in index:
                q = questions[int(k)]
                row = flat[s]
                if q["type"] == "yesno":
                    py = float(row[1]) / max(float(row[0]) + float(row[1]), EPS)
                    p, bad = _norm([py if o == "yes" else 1.0 - py for o in q["options"]])
                else:
                    p, bad = _norm(row[:len(q["options"])])
                flags += int(bad)
                out.append({"id": q["id"], "probs": p})
            results.append({"answers": out, "tokens": unique_tokens([built[i]]), "flags": flags})
        return results

    def answer_batch(self, items, mode="independent"):
        if mode == "packed":
            return self.answer_batch_packed(items)
        return [self.answer_one(it["state"], it["questions"]) for it in items]


import re as _re


def _slug(x, i):
    x = _re.sub(r"[^a-z0-9]+", "_", (x or "").lower()).strip("_")[:28]
    return f"q{i}_{x}" if x else f"q{i}"


class InternDecisionReader:

    def __init__(self, path, device="cuda"):
        if path not in sys.path:
            sys.path.insert(0, path)
        import importlib
        inf = importlib.import_module("inference")
        self.eng = inf.DecisionEngine(checkpoint=path, device=device, max_length=int(os.environ.get("INTERN_MAX_LENGTH", "16384")))
        self.name = "intern-decision-4b"

    @torch.no_grad()
    def answer_one(self, state, questions):
        qs, names = {}, []
        for i, q in enumerate(questions):
            nm = _slug(q.get("label") or q.get("qid"), i); names.append(nm)
            if q["type"] == "yesno":
                qs[nm] = {"type": "noul", "instructions": q["text"]}
            elif q["type"] == "choice":
                qs[nm] = {"type": "choice", "instructions": q["text"], "criteria": {o: "" for o in q["options"]}}
            else:
                qs[nm] = {"type": "score", "instructions": q["text"], "criteria": list(q["options"])}
        out, flags, tok = [], 0, 0
        for k in range(0, len(names), 16):
            sub = {n: qs[n] for n in names[k:k + 16]}
            r = self.eng.predict({"state": state, "questions": sub})
            tok += int((r.get("usage") or {}).get("input_tokens", 0) or 0)
            for n in names[k:k + 16]:
                q = questions[names.index(n)]
                pr = r["answers"][n]["probabilities"]
                if q["type"] == "yesno":
                    p = [pr.get("yes", 0.0) if o == "yes" else pr.get("no", 0.0) for o in q["options"]]
                elif q["type"] == "choice":
                    p = [pr.get(o, 0.0) for o in q["options"]]
                else:
                    p = [pr.get(str(j), 0.0) for j in range(len(q["options"]))]
                p, bad = _norm(p); flags += int(bad)
                out.append({"id": q["id"], "probs": p})
        return {"answers": out, "tokens": tok, "flags": flags}

    def answer_batch(self, items, mode=None):
        return [self.answer_one(it["state"], it["questions"]) for it in items]


class LayaReader:

    def __init__(self, path, device="cuda"):
        from laya import Agent
        self.a = Agent(path, device=device)
        self.name = "laya"

    def answer_one(self, state, questions):
        qs, names = {}, []
        for i, q in enumerate(questions):
            nm = _slug(q.get("label") or q.get("qid"), i); names.append(nm)
            if q["type"] == "yesno":
                qs[nm] = {"type": "noul", "instructions": q["text"]}
            elif q["type"] == "choice":
                qs[nm] = {"type": "choice", "instructions": q["text"], "criteria": {o: "" for o in q["options"]}}
            else:
                qs[nm] = {"type": "score", "instructions": q["text"], "criteria": list(q["options"])}
        r = self.a.predict(state, qs)
        out, flags = [], 0
        for nm, q in zip(names, questions):
            a = r["answers"][nm]
            if q["type"] == "yesno":
                py = float(a.get("noul", 0.5))
                p = [py if o == "yes" else 1.0 - py for o in q["options"]]
            elif q["type"] == "choice":
                pr = a.get("probabilities", {}); p = [pr.get(o, 0.0) for o in q["options"]]
            else:
                pr = a.get("probabilities", {}); p = [pr.get(str(j), 0.0) for j in range(len(q["options"]))]
            p, bad = _norm(p); flags += int(bad)
            out.append({"id": q["id"], "probs": p})
        u = r.get("usage") or {}
        return {"answers": out, "tokens": int(u.get("input_tokens", 0) or 0), "flags": flags,
                "truncated": bool(u.get("truncated", False))}

    def answer_batch(self, items, mode=None):
        return [self.answer_one(it["state"], it["questions"]) for it in items]


class KevReader:

    def __init__(self, path, device="cuda"):
        kev_src = os.path.join(os.environ["ITR"], "opt", "kev")
        if kev_src not in sys.path:
            sys.path.insert(0, kev_src)
        from kev.predictors import LocalPredictor
        from kev.model import SERVE_MAX_STATE, SERVE_MAX_BRANCH, SERVE_MAX_PACKED
        from kev.checkpoint import LoadOptions
        self.p = LocalPredictor(path, device, opts=LoadOptions(dtype=torch.bfloat16, merge=True),
                                context=dict(max_state=SERVE_MAX_STATE, max_branch=SERVE_MAX_BRANCH, max_packed=SERVE_MAX_PACKED))
        self.name = "kev-0.8b"

    def answer_one(self, state, questions):
        qs, names = {}, []
        for i, q in enumerate(questions):
            nm = _slug(q.get("label") or q.get("qid"), i); names.append(nm)
            if q["type"] == "yesno":
                qs[nm] = {"type": "noul", "instructions": q["text"]}
            elif q["type"] == "choice":
                qs[nm] = {"type": "choice", "instructions": q["text"], "criteria": {o: "" for o in q["options"]}}
            else:
                qs[nm] = {"type": "score", "instructions": q["text"], "criteria": list(q["options"])}
        rec = {"state": state, "questions": {}}
        for nm, spec in qs.items():
            lab = False if spec["type"] == "noul" else (next(iter(spec["criteria"])) if spec["type"] == "choice" else 0)
            rec["questions"][nm] = dict(spec, label=lab, src="itr")
        r = self.p(rec)
        out, flags = [], 0
        for nm, q in zip(names, questions):
            pr = r["probabilities"][nm]
            if q["type"] == "yesno":
                p = [pr.get("true", 0.0) if o == "yes" else pr.get("false", 0.0) for o in q["options"]]
            elif q["type"] == "choice":
                p = [pr.get(o, 0.0) for o in q["options"]]
            else:
                p = [pr.get(str(j), 0.0) for j in range(len(q["options"]))]
            p, bad = _norm(p); flags += int(bad)
            out.append({"id": q["id"], "probs": p})
        return {"answers": out, "tokens": int(r.get("input_tokens", 0)), "flags": flags}

    def answer_batch(self, items, mode=None):
        return [self.answer_one(it["state"], it["questions"]) for it in items]


class LuxReader:

    def __init__(self, path, device="cuda", load_kwargs=None):
        from transformers import AutoModel
        self.m = AutoModel.from_pretrained(path, trust_remote_code=True, **(load_kwargs or {}))
        self.name = "lux-9b"

    def answer_one(self, state, questions):
        qs, names = {}, []
        for i, q in enumerate(questions):
            nm = _slug(q.get("label") or q.get("qid"), i); names.append(nm)
            if q["type"] == "yesno":
                qs[nm] = {"type": "noul", "instructions": q["text"]}
            elif q["type"] == "choice":
                qs[nm] = {"type": "choice", "instructions": q["text"], "criteria": {o: "" for o in q["options"]}}
            else:
                qs[nm] = {"type": "score", "instructions": q["text"], "criteria": list(q["options"])}
        r = self.m.system_one(state=state, questions=qs)
        out, flags = [], 0
        for nm, q in zip(names, questions):
            a = r["answers"][nm]
            if q["type"] == "yesno":
                py = float(a.get("noul", 0.5))
                p = [py if o == "yes" else 1.0 - py for o in q["options"]]
            else:
                pr = a.get("probabilities") or {}
                p = [pr.get(o, 0.0) for o in q["options"]] if q["type"] == "choice" else [pr.get(str(j), 0.0) for j in range(len(q["options"]))]
            p, bad = _norm(p); flags += int(bad)
            out.append({"id": q["id"], "probs": p})
        u = r.get("usage") or {}
        return {"answers": out, "tokens": int(u.get("input_tokens", 0) or 0), "flags": flags}

    def answer_batch(self, items, mode=None):
        return [self.answer_one(it["state"], it["questions"]) for it in items]


def build_reader(name, path, eager=False):
    if name.startswith("kev"):
        return KevReader(path)
    if name.startswith("lux"):
        return LuxReader(path)
    if name.startswith("laya"):
        return LayaReader(path)
    if name.startswith("intern"):
        return InternDecisionReader(path)
    if name.startswith("decider"):
        return DeciderReader(path, use_graphs=not eager)
    raise KeyError(name)
