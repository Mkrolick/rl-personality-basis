"""Fixed Dolly-15k open-ended split (seed 0) shared by every run and evaluation."""
from __future__ import annotations

import random

OPEN_ENDED = {"open_qa", "general_qa", "brainstorming", "creative_writing"}


def build_splits(seed: int = 0, n_train: int = 4000, n_test: int = 500):
    from datasets import Dataset, load_dataset
    ds = load_dataset("databricks/databricks-dolly-15k", split="train")
    ds = ds.filter(lambda r: r["category"] in OPEN_ENDED and not r["context"])
    idx = list(range(len(ds)))
    random.Random(seed).shuffle(idx)
    to_rows = lambda ids: [{"prompt": [{"role": "user", "content": ds[i]["instruction"]}],
                            "category": ds[i]["category"]} for i in ids]
    return Dataset.from_list(to_rows(idx[:n_train])), Dataset.from_list(to_rows(idx[n_train:n_train + n_test]))
