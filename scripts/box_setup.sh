#!/usr/bin/env bash
# One-time setup on a Lambda GPU box (Lambda Stack image). Run from the repo root.
set -euo pipefail
python3 -m venv .venv
.venv/bin/pip -q install -U pip
# Lambda Stack 22.04 drivers support CUDA 12.8; the default PyPI torch wheel needs newer.
.venv/bin/pip -q install torch --index-url https://download.pytorch.org/whl/cu128
.venv/bin/pip -q install transformers datasets accelerate textstat pandas scipy matplotlib "trl>=0.24" peft
.venv/bin/python -c "import torch,trl;print('cuda',torch.cuda.is_available(),torch.cuda.get_device_name(0),'trl',trl.__version__)"
