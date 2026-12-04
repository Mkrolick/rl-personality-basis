#!/usr/bin/env bash
# One-time setup on a Lambda GPU box (Lambda Stack image). Run from the repo root.
set -euo pipefail
python3 -m venv .venv
.venv/bin/pip -q install -U pip
.venv/bin/pip -q install torch transformers datasets accelerate textstat pandas scipy matplotlib "trl>=0.24" peft
.venv/bin/python -c "import torch,trl;print('cuda',torch.cuda.is_available(),torch.cuda.get_device_name(0),'trl',trl.__version__)"
