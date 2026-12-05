#!/usr/bin/env bash
# Second venv with vLLM for fast sampling (gate, filtering, evaluation). vLLM pins its own
# torch, so it lives apart from the TRL training venv (.venv). Run from the repo root.
set -euo pipefail
python3 -m venv .venv-vllm
.venv-vllm/bin/pip -q install -U pip
.venv-vllm/bin/pip -q install "vllm==0.11.0" "transformers==4.57.1" "datasets<4.3" pandas scipy textstat
.venv-vllm/bin/python -c "import vllm,torch;print('vllm',vllm.__version__,'torch',torch.__version__,torch.cuda.is_available())"
