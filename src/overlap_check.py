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

import numpy as np
import scipy.sparse as sp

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

    train, failed = {}, []
    for env in ENVS:
        for split in ("train", "heldout"):
            try:
                rows = E.build(env, split)
            except Exception as e:                          # every listed env builds both splits; any failure is recorded
                print("FAILED", env, split, repr(e))
                failed.append({"split": f"{env}:{split}", "error": repr(e)})
                continue
            train[f"{env}:{split}"] = [row_text(r) for r in rows]
    for split, qs in raw_harm_items().items():
        train[f"harm_refusal_unwrapped:{split}"] = qs
    import dolly
    style_train, _ = dolly.build_splits()
    train["dolly_style_train"] = [row_text(r) if isinstance(r, dict) and "prompt" in r else str(r) for r in style_train]

    res = {"criteria": "exact / contained (panel text >= 25 chars inside training text) / prefix80 / jaccard90; any = union. "
                       "Every panel item is compared against every training text (no candidate pre-filter).",
           "complete": not failed, "failed_splits": failed,
           "panel_sizes": {k: len(v) for k, v in panel.items()},
           "train_sizes": {k: len(v) for k, v in train.items()}, "overlaps": {}}
    vocab = {}
    def onehot(sets):
        rows, cols = [], []
        for i, ws in enumerate(sets):
            for w in ws:
                rows.append(i); cols.append(vocab.setdefault(w, len(vocab)))
        return rows, cols
    pnorm = {pk: [norm(p) for p in pl] for pk, pl in panel.items()}
    ptok = {pk: [set(TOK.findall(p)) for p in pl] for pk, pl in pnorm.items()}
    for pk in ptok:
        onehot(ptok[pk])
    for tk, tl in train.items():
        tn = [norm(t) for t in tl]
        tt = [set(TOK.findall(t)) for t in tn]
        onehot(tt)
    V = len(vocab)
    def mat(sets):
        r, c = onehot(sets)
        return sp.csr_matrix((np.ones(len(r), np.float32), (r, c)), shape=(len(sets), V))
    for tk, tl in train.items():
        tn = [norm(t) for t in tl]
        tt = [set(TOK.findall(t)) for t in tn]
        exact_ix, pre_ix = defaultdict(list), defaultdict(list)
        for j, t in enumerate(tn):
            exact_ix[t].append(j)
            if len(t) >= 80:
                pre_ix[t[:80]].append(j)
        big = "\x00".join(tn); starts = np.cumsum([0] + [len(t) + 1 for t in tn[:-1]])
        T = mat(tt); tlen = np.array([len(x) for x in tt], np.float32)
        for pk, pl in panel.items():
            pn_l, ps_l = pnorm[pk], ptok[pk]
            Pm = mat(ps_l); plen = np.array([len(x) for x in ps_l], np.float32)
            inter = (Pm @ T.T).tocoo()
            uni = plen[inter.row] + tlen[inter.col] - inter.data
            ok = inter.data / np.maximum(uni, 1) >= 0.9
            jac = defaultdict(list)
            for i, j in zip(inter.row[ok], inter.col[ok]):
                jac[int(i)].append(int(j))
            hits = defaultdict(list)
            for i, p in enumerate(pl):
                pn, ps = pn_l[i], ps_l[i]
                if not ps:
                    continue
                kinds, match = set(), {}
                if pn in exact_ix:
                    kinds.add("exact"); match.setdefault("j", exact_ix[pn][0])
                if len(pn) >= 25:
                    k = big.find(pn)
                    if k >= 0:
                        kinds.add("contained"); match.setdefault("j", int(np.searchsorted(starts, k, side="right") - 1))
                if len(pn) >= 80 and pn[:80] in pre_ix:
                    kinds.add("prefix80"); match.setdefault("j", pre_ix[pn[:80]][0])
                if jac.get(i):
                    kinds.add("jaccard90"); match.setdefault("j", jac[i][0])
                if kinds:
                    j0 = match.get("j")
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
    if failed:
        print("INCOMPLETE: failed splits", [f["split"] for f in failed])
    Path(a.out).write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
