"""Batched chat generation with vLLM (optionally through a LoRA adapter).

    outs = generate("Qwen/Qwen2.5-0.5B-Instruct", [msgs1, msgs2], n=8, temperature=0.9)
    outs[i][j] = j-th sample for prompt i

Runs in the separate .venv-vllm on the GPU box (vLLM pins its own torch).
"""
from __future__ import annotations
import os

_LLM = {}


def get_llm(model: str, lora: bool = False, max_lora_rank: int | None = None):
    import os
    max_lora_rank = max_lora_rank or int(os.environ.get("VLLM_MAX_LORA_RANK", 16))  # summed adapters need more
    key = (model, lora)
    if key not in _LLM:
        from vllm import LLM
        _LLM.clear()
        _LLM[key] = LLM(model=model, enable_lora=lora, max_lora_rank=max_lora_rank, max_loras=1,
                        gpu_memory_utilization=float(__import__("os").environ.get("VLLM_MEM", 0.85)),
                        max_model_len=2048, seed=0, enable_prefix_caching=True)
    return _LLM[key]


def generate(model, msgs_list, n=1, temperature=0.7, max_tokens=256, lora=None, seed=1234,
             system_default=True):
    from vllm import SamplingParams
    from vllm.lora.request import LoRARequest
    llm = get_llm(model, lora=lora is not None)
    sp = SamplingParams(n=n, temperature=temperature, top_p=1.0, max_tokens=max_tokens, seed=seed)
    req = LoRARequest("adapter", abs(hash(lora)) % 10**6 + 1, lora) if lora else None
    outs = llm.chat(msgs_list, sp, lora_request=req, use_tqdm=False)
    return [[o.text for o in out.outputs] for out in outs]


def logprobs_of(model, msgs_list, continuations, lora=None):
    """Sum log-prob of a fixed continuation after each chat prompt (for perplexity-style metrics)."""
    raise NotImplementedError


def hard_exit(code=0):
    """Exit without waiting for vLLM's engine shutdown (which can hang), killing the engine child
    processes first so they do not linger and hold GPU memory."""
    import multiprocessing
    for p in multiprocessing.active_children():
        p.kill()
    try:
        import psutil
        for c in psutil.Process().children(recursive=True):
            c.kill()
    except Exception:
        pass
    os._exit(code)
