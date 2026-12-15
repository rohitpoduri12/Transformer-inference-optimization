import json
import platform
import time
from pathlib import Path

import psutil
import requests
import torch

import config
from engine import InferenceEngine
from ollama_engine import OllamaEngine


def run_benchmark(engine, get_peak_memory_mb, before_timed_runs=None, num_warmup: int = 1, num_runs: int = 3):
    results = []

    for name, prompt in config.PROMPTS.items():
        for _ in range(num_warmup):
            engine.generate(prompt)

        if before_timed_runs:
            before_timed_runs()

        run_metrics = []
        for _ in range(num_runs):
            result = engine.generate(prompt)
            run_metrics.append(
                {
                    "prompt_tokens": result.prompt_tokens,
                    "output_tokens": result.output_tokens,
                    "ttft_s": result.ttft_s,
                    "total_time_s": result.total_time_s,
                    "decode_tokens_per_sec": result.decode_tokens_per_sec,
                }
            )

        peak_memory_mb = get_peak_memory_mb()
        avg = lambda key: sum(m[key] for m in run_metrics) / len(run_metrics)

        results.append(
            {
                "prompt_name": name,
                "prompt_tokens": run_metrics[0]["prompt_tokens"],
                "output_tokens": run_metrics[0]["output_tokens"],
                "avg_ttft_s": avg("ttft_s"),
                "avg_total_time_s": avg("total_time_s"),
                "avg_decode_tokens_per_sec": avg("decode_tokens_per_sec"),
                "peak_memory_mb": peak_memory_mb,
                "runs": run_metrics,
            }
        )

    return results


def run_hf_benchmark():
    print(f"Loading {config.MODEL_ID} on {config.DEVICE} ({config.DTYPE})...")
    engine = InferenceEngine()

    def get_peak_memory_mb():
        if engine.device == "cpu":
            return psutil.Process().memory_info().rss / (1024 ** 2)
        torch.cuda.synchronize()
        return torch.cuda.max_memory_allocated() / (1024 ** 2)

    before_timed_runs = torch.cuda.reset_peak_memory_stats if engine.device == "cuda" else None

    print("Running HuggingFace baseline benchmark...\n")
    results = run_benchmark(engine, get_peak_memory_mb, before_timed_runs)

    return {
        "model_id": config.MODEL_ID,
        "device": config.DEVICE,
        "dtype": str(config.DTYPE),
        "results": results,
    }


def run_ollama_benchmark():
    print(f"Connecting to Ollama at {config.OLLAMA_HOST} (model={config.OLLAMA_MODEL})...")
    engine = OllamaEngine()

    print("Running Ollama reference benchmark...\n")
    results = run_benchmark(engine, engine.loaded_model_memory_mb)

    return {
        "model_id": config.OLLAMA_MODEL,
        "device": "ollama",
        "dtype": "gguf (quantization managed by Ollama)",
        "results": results,
    }


def print_summary(label: str, backend: dict):
    for r in backend["results"]:
        print(
            f"  {label:<12} [{r['prompt_name']:>6}] prompt_tokens={r['prompt_tokens']:<4} "
            f"ttft={r['avg_ttft_s'] * 1000:7.1f}ms  "
            f"decode={r['avg_decode_tokens_per_sec']:6.2f} tok/s  "
            f"peak_mem={r['peak_memory_mb']:7.1f}MB"
        )


def main():
    Path(config.RESULTS_DIR).mkdir(exist_ok=True)

    backends = {"huggingface": run_hf_benchmark()}

    try:
        backends["ollama"] = run_ollama_benchmark()
    except requests.exceptions.ConnectionError:
        print(f"Could not reach Ollama at {config.OLLAMA_HOST} -- skipping that baseline.\n")
    except requests.exceptions.HTTPError as exc:
        print(f"Ollama request failed ({exc}) -- is {config.OLLAMA_MODEL} pulled? skipping that baseline.\n")

    output = {
        "platform": platform.platform(),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "backends": backends,
    }

    out_path = Path(config.RESULTS_DIR) / f"baseline_comparison_{config.DEVICE}.json"
    out_path.write_text(json.dumps(output, indent=2))

    print("Summary:")
    for label, backend in backends.items():
        print_summary(label, backend)

    print(f"\nSaved results to {out_path}")


if __name__ == "__main__":
    main()
