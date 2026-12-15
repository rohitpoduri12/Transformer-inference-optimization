import json
import time

import requests

import config
from engine import GenerationResult


class OllamaEngine:
    """Reference baseline: generation via a local Ollama server (llama.cpp).

    Not part of the from-scratch optimization path -- Ollama's weights,
    quantization, and KV cache are opaque. This exists purely as a
    production-engine comparison point for the InferenceEngine baseline.
    """

    device = "ollama"

    def __init__(self, model: str = config.OLLAMA_MODEL, host: str = config.OLLAMA_HOST):
        self.model = model
        self.host = host.rstrip("/")

    def generate(self, prompt: str, max_new_tokens: int = None) -> GenerationResult:
        max_new_tokens = max_new_tokens or config.GENERATION_DEFAULTS["max_new_tokens"]

        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": True,
            # temperature=0 is llama.cpp's greedy-equivalent, matching the
            # baseline engine's do_sample=False for a fair comparison.
            "options": {"num_predict": max_new_tokens, "temperature": 0},
        }

        start = time.perf_counter()
        response = requests.post(f"{self.host}/api/generate", json=payload, stream=True)
        response.raise_for_status()

        token_timestamps = []
        chunks = []
        final = {}
        for line in response.iter_lines():
            if not line:
                continue
            data = json.loads(line)
            if data.get("response"):
                token_timestamps.append(time.perf_counter())
                chunks.append(data["response"])
            if data.get("done"):
                final = data
        end = time.perf_counter()

        token_latencies = [token_timestamps[0] - start] if token_timestamps else []
        token_latencies += [t2 - t1 for t1, t2 in zip(token_timestamps, token_timestamps[1:])]

        return GenerationResult(
            prompt=prompt,
            generated_text="".join(chunks),
            prompt_tokens=final.get("prompt_eval_count", 0),
            output_tokens=final.get("eval_count", len(token_timestamps)),
            ttft_s=token_latencies[0] if token_latencies else end - start,
            token_latencies_s=token_latencies,
            total_time_s=end - start,
        )

    def loaded_model_memory_mb(self) -> float:
        """Memory of the currently loaded model, via Ollama's /api/ps.

        Approximate: reflects whatever Ollama/llama.cpp has resident for
        this model, not a measurement scoped to a single generate() call.
        """
        response = requests.get(f"{self.host}/api/ps")
        response.raise_for_status()
        for m in response.json().get("models", []):
            if m.get("model") == self.model:
                return m.get("size_vram", m.get("size", 0)) / (1024 ** 2)
        return 0.0
