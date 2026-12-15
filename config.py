import os

import torch

# Swap via env var later (e.g. DEVICE=cuda) once optimization work starts.
DEVICE = os.environ.get("DEVICE", "cpu")
MODEL_ID = os.environ.get("MODEL_ID", "meta-llama/Llama-3.2-1B-Instruct")

# Required for gated models (e.g. the default Llama checkpoint): a read
# token from https://huggingface.co/settings/tokens, passed via env var
# rather than hardcoded. Unset is fine for ungated models.
HF_TOKEN = os.environ.get("HF_TOKEN")

# fp32 on CPU is the honest baseline; GPU runs default to fp16.
DTYPE = torch.float32 if DEVICE == "cpu" else torch.float16

SEED = 42

GENERATION_DEFAULTS = {
    "max_new_tokens": 128,
    # Greedy decoding keeps output deterministic so later optimizations
    # (quantization, custom kernels, ...) can be compared apples-to-apples.
    "do_sample": False,
}

# Different prompt lengths exercise prefill vs. decode differently.
PROMPTS = {
    "short": "The capital of France is",
    "medium": (
        "Write a short paragraph explaining how transformers process sequences "
        "of text, covering attention and feed-forward layers."
    ),
    "long": (
        "Summarize the key ideas behind the attention mechanism in transformer "
        "models, including how queries, keys, and values interact, why "
        "positional information matters, and how this differs from recurrent "
        "neural networks. Provide a detailed, multi-paragraph explanation."
    ),
}

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")

# Reference baseline: a local Ollama server (llama.cpp), for comparing
# against production-grade inference rather than the from-scratch path above.
OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "llama3.2:1b")

