import hashlib, json, os, sys, tarfile, time
from itr.common import ITR
from itr.run.worker import code_hash
from itr.cards.typed import CARD_QIDS, CARD_QIDS_WEB_FIX, FEATURE_QIDS


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()[:16] if os.path.exists(p) else None


def main():
    D = json.load(open(sys.argv[1]))
    gates = json.load(open(os.path.join(ITR, "configs/main/gates.json")))
    ch = code_hash()
    snap = os.path.join(ITR, "configs/main", f"FROZEN_code_{ch}.tar.gz")
    with tarfile.open(snap, "w:gz") as tf:
        tf.add(os.path.join(ITR, "src", "itr"), arcname="itr", filter=lambda ti: None if "__pycache__" in ti.name else ti)
    F = dict(frozen_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), code_hash=ch, code_snapshot=os.path.relpath(snap, ITR),
             L0=D["L0"], card_qids=CARD_QIDS, card_qids_web_fix=CARD_QIDS_WEB_FIX, feature_qids=FEATURE_QIDS, card_variant_web=D.get("card_variant_web"),
             card_caps=dict(default=dict(answers=6, tokens=60, handle_tokens=20), web_fix=dict(answers=8, tokens=80, handle_tokens=20)),
             repair=D["repair"], tau_r=D["tau_r"], stall_hint=D.get("stall", False), repair_lists="ephemeral ()",
             repair_map=D.get("repair_map"), web_option_line="actionable option line on item pages ()",
             fuzzy_thr=D["fuzzy_thr"], s1_menu_sciw=D.get("s1_menu_sciw", True),
             gate_mode=(json.load(open(os.path.join(ITR, "configs/main/gate_mode.json"))) if os.path.exists(os.path.join(ITR, "configs/main/gate_mode.json")) else None),
             amendments=[" (2026-10-06): WebShop affordance cards; ITR+Mask(w=1)", "Read rate: closed-loop operating points; ephemeral R3/R4 lists; repair variant by pooled dev successes",
                         " stall hint; action confidence / decide-then-verify; cards frozen",
                         "Repair: actionable option lines (web/webhtml); per-setting repair switch",
                         " scope = alf, sciw, webhtml (web dropped from the main run; dev results kept); go = read-rate selection pass on sciw and webhtml"],
             settings=D.get("settings"), settings_dropped=D.get("settings_dropped"),
             gates={st: dict(g, controller_sha=sha(os.path.join(ITR, g["controller"])) if g.get("controller") else None) for st, g in gates.items()},
             summ_k=D.get("summ_k"), mask_w=D.get("mask_w"), webhtml_n=D["webhtml_n"], reader=dict(model="Mapika/decider-2b@533964dae8be", mode="eager"),
             agent=dict(model="Qwen/Qwen3.5-9B@c202236235762e1c871ad0ccb60c8ee5ba337b9a", thinking=False, max_new_tokens=128),
             episodes_sha=sha(os.path.join(ITR, "configs/main/episodes.json")), methods=D["methods"], notes=D.get("notes", []))
    s = json.dumps(F, indent=1, sort_keys=True)
    F["sha256"] = hashlib.sha256(s.encode()).hexdigest()[:16]
    json.dump(F, open(os.path.join(ITR, "configs/main/FROZEN.json"), "w"), indent=1)
    print("FROZEN", F["sha256"], "code", ch)


if __name__ == "__main__":
    main()
