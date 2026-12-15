import threading
import time
from dataclasses import dataclass, field

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer

import config


@dataclass
class GenerationResult:
    prompt: str
    generated_text: str
    prompt_tokens: int
    output_tokens: int
    ttft_s: float
    token_latencies_s: list = field(default_factory=list)
    total_time_s: float = 0.0

    @property
    def decode_tokens_per_sec(self) -> float:
        if len(self.token_latencies_s) <= 1:
            return 0.0
        decode_time = sum(self.token_latencies_s[1:])
        return (len(self.token_latencies_s) - 1) / decode_time if decode_time > 0 else 0.0


class InferenceEngine:
    """Baseline inference engine: vanilla HuggingFace model + generate().

    Every later optimization (quantization, custom kernels, KV-cache
    tricks, batching) gets measured against this.
    """

    def __init__(self, model_id: str = config.MODEL_ID, device: str = config.DEVICE, dtype=config.DTYPE):
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, token=config.HF_TOKEN)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype, token=config.HF_TOKEN)
        self.model.to(self.device)
        self.model.eval()

    @torch.no_grad()
    def generate(self, prompt: str, max_new_tokens: int = None) -> GenerationResult:
        max_new_tokens = max_new_tokens or config.GENERATION_DEFAULTS["max_new_tokens"]

        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        prompt_tokens = inputs["input_ids"].shape[1]

        streamer = TextIteratorStreamer(self.tokenizer, skip_prompt=True, skip_special_tokens=True)
        gen_kwargs = dict(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=config.GENERATION_DEFAULTS["do_sample"],
            use_cache=True,
            streamer=streamer,
        )

        error_box = {}

        def _run():
            try:
                self.model.generate(**gen_kwargs)
            except Exception as exc:  # surfaced on the main thread below
                error_box["error"] = exc

        thread = threading.Thread(target=_run)

        start = time.perf_counter()
        thread.start()

        token_timestamps = []
        chunks = []
        for chunk in streamer:
            token_timestamps.append(time.perf_counter())
            chunks.append(chunk)
        thread.join()
        end = time.perf_counter()

        if "error" in error_box:
            raise error_box["error"]

        token_latencies = [token_timestamps[0] - start] if token_timestamps else []
        token_latencies += [t2 - t1 for t1, t2 in zip(token_timestamps, token_timestamps[1:])]

        return GenerationResult(
            prompt=prompt,
            generated_text="".join(chunks),
            prompt_tokens=prompt_tokens,
            output_tokens=len(token_timestamps),
            ttft_s=token_latencies[0] if token_latencies else end - start,
            token_latencies_s=token_latencies,
            total_time_s=end - start,
        )
