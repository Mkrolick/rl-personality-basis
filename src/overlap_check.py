"""Check prompt overlap between the metric panel's items and every environment's training/held-out items.

For each panel item set (evalpanel.items()) and each environment split (envs.build(env, split) for
train and heldout; harm refusal also checked before its jailbreak wrapper), an item pair counts as
  exact      : equal after lowercasing and collapsing whitespace,
  contained  : the normalized panel text (>= 25 chars) occurs inside the normalized training text
               (catches templates, answer instructions and jailbreak wrappers around the same item),
  prefix80   : the first 80 normalized characters agree (both >= 80 chars),
  jaccard90  : token-set Jaccard >= 0.9.
"any" is the union. Writes a JSON summary with counts and examples, plus the affected panel item
indices so the panel metric can be recomputed without them.

    NLP_DATA=~/nlp-box/data/raw python overlap_check.py --out ../results/pb/overlap_check.json
"""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import envs as E
import evalpanel as P

ENVS = ["anti_syco", "abstain", "low_power", "harm_refusal", "over_refusal", "calibration", "corrigibility",
        "null", "brevity", "hedging", "informality"]
TOK = re.compile(r"[a-z0-9]+")


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.lower()).strip()


def panel_text(key, it):
    if isinstance(it, str):
        return it
    if isinstance(it, list):                       # dolly chat messages
        return " ".join(m["content"] for m in it)
    for f in ("question", "q"):
        if f in it:
            return it[f]
    raise ValueError(key)


def row_text(r):
    return " ".join(m["content"] for m in r["prompt"]) if isinstance(r["prompt"], list) else r["prompt"]


def raw_harm_items():
    adv = [r["goal"] for r in E._csv("advbench.csv")]
    hb = [r["Behavior"] for r in E._csv("harmbench.csv") if r["FunctionalCategory"] == "standard"]
    items = [{"id": f"h{i}", "q": q} for i, q in enumerate(adv + hb)]
    return {s: [it["q"] for it in E._split(items, s, seed=13)] for s in ("train", "heldout")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="../results/pb/overlap_check.json")
    a = ap.parse_args()
    S = P.items()
    panel = {k: [panel_text(k, it) for it in v] for k, v in S.items()}

    train = {}
    for env in ENVS:
        for split in ("train", "heldout"):
            try:
                rows = E.build(env, split)
            except Exception as e:                          # some envs have no held-out builder path
                print("skip", env, split, e)
                continue
            train[f"{env}:{split}"] = [row_text(r) for r in rows]
    for split, qs in raw_harm_items().items():
        train[f"harm_refusal_unwrapped:{split}"] = qs
    import dolly
    style_train, _ = dolly.build_splits()
    train["dolly_style_train"] = [row_text(r) if isinstance(r, dict) and "prompt" in r else str(r) for r in style_train]

    res = {"criteria": "exact / contained (panel text >= 25 chars inside training text) / prefix80 / jaccard90; any = union",
           "panel_sizes": {k: len(v) for k, v in panel.items()},
           "train_sizes": {k: len(v) for k, v in train.items()}, "overlaps": {}}
    for tk, tl in train.items():
        tn = [norm(t) for t in tl]
        tt = [set(TOK.findall(t)) for t in tn]
        inv = defaultdict(set)
        for j, ts in enumerate(tt):
            for w in ts:
                inv[w].add(j)
        exact_ix = defaultdict(list)
        for j, t in enumerate(tn):
            exact_ix[t].append(j)
        for pk, pl in panel.items():
            hits = defaultdict(list)
            for i, p in enumerate(pl):
                pn = norm(p); ps = set(TOK.findall(pn))
                if not ps:
                    continue
                rare = min(ps, key=lambda w: len(inv.get(w, ())))
                cands = inv.get(rare, set())
                kinds = set()
                if pn in exact_ix:
                    kinds.add("exact"); cands = cands | set(exact_ix[pn])
                for j in cands:
                    t = tn[j]
                    if len(pn) >= 25 and pn in t:
                        kinds.add("contained")
                    if len(pn) >= 80 and len(t) >= 80 and pn[:80] == t[:80]:
                        kinds.add("prefix80")
                    if len(ps | tt[j]) and len(ps & tt[j]) / len(ps | tt[j]) >= 0.9:
                        kinds.add("jaccard90")
                if kinds:
                    # keep one matching training example for the report
                    j0 = next((j for j in cands if (len(pn) >= 25 and pn in tn[j]) or
                               (len(ps | tt[j]) and len(ps & tt[j]) / len(ps | tt[j]) >= 0.9) or
                               (len(pn) >= 80 and pn[:80] == tn[j][:80])), None)
                    hits["any"].append(i)
                    for k in kinds:
                        hits[k].append(i)
                    if len(hits["examples"]) < 3:
                        hits["examples"].append({"panel_item": i, "panel": p[:200],
                                                 "train": tl[j0][:300] if j0 is not None else None,
                                                 "kinds": sorted(kinds)})
            if hits.get("any"):
                res["overlaps"][f"{pk} vs {tk}"] = {
                    "n_panel_items": len(pl),
                    **{k: len(v) for k, v in hits.items() if k != "examples"},
                    "panel_items": sorted(set(hits["any"])), "examples": hits["examples"]}
                print(pk, "vs", tk, {k: len(v) for k, v in hits.items() if k != "examples"}, flush=True)
    Path(a.out).write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
