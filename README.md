# Transformer Inference Engine — v2

A from-scratch exploration of transformer inference optimization, built on top of
vanilla PyTorch + HuggingFace. The goal is to start from an honest, unoptimized
baseline and progressively layer in optimizations (quantization, custom kernels,
KV-cache tricks, batching) while measuring the actual speedup/memory delta each
one buys.

This is **v2** of the project — a clean restart of the earlier
`Transformer-inference-optimization` prototype, now organized around a stable
`InferenceEngine` interface so every optimization can be benchmarked against the
same baseline.

## Current status: vanilla baseline only

Right now this repo implements **one thing**: a correct, unoptimized baseline —
vanilla `AutoModelForCausalLM.generate()`, runnable on CPU (fp32) or GPU (fp16
via `DEVICE=cuda`). No quantization, no custom kernels, no KV-cache tricks
beyond what HuggingFace already does by default. Everything else (see
Roadmap below) builds on top of this.

## Model

Default model: **`meta-llama/Llama-3.2-1B-Instruct`** (modern architecture —
RoPE, grouped-query attention, RMSNorm, SwiGLU — so later optimizations have
something real to bite into; 1B params fits comfortably even unquantized on a
laptop GPU with 6–8GB VRAM once GPU work starts). The model is gated on
HuggingFace, so it requires an authenticated HF session with the license
accepted on the model page.

To experiment with a different (e.g. ungated) model, override it via env var:
`MODEL_ID=gpt2 python main.py`.

## Reference baseline: Ollama

Alongside the from-scratch path, `ollama_engine.py` and `benchmark_ollama.py`
provide a second baseline that generates through a local Ollama server
(llama.cpp) instead of PyTorch/HuggingFace. This is a comparison point, not
part of the optimization path: Ollama's weights, GGUF quantization, and KV
cache are opaque, so nothing about its internals can be inspected, profiled,
or swapped out. It exists purely to answer "how does a production inference
engine perform on this hardware" as a sanity check against the numbers this
project's own optimizations eventually produce.

**Setup**: requires Ollama running locally (`OLLAMA_HOST`, default
`http://localhost:11434`) with a model pulled (`OLLAMA_MODEL`, default
`llama3.2:1b`, matching the primary model's size for a fair comparison):

```bash
ollama pull llama3.2:1b
python benchmark.py
```

If a different model is already pulled, point at it instead, e.g.
`OLLAMA_MODEL=llama3.1:latest python benchmark.py` — useful for a quick
check, but numbers from a differently-sized model aren't a fair comparison
against the 1B baseline. If Ollama isn't running, `benchmark.py` skips this
half and reports the HuggingFace baseline alone.

**How the metrics are obtained**: `OllamaEngine.generate()` posts to
`/api/generate` with `stream=True` and reads the response line by line, each
line a JSON chunk `{"response": "<token text>", "done": false}` until a final
chunk with `"done": true` plus Ollama's own counters
(`prompt_eval_count`, `eval_count`, timings in nanoseconds). TTFT and decode
tokens/sec are computed from wall-clock timestamps taken as each chunk
arrives — the same method used for the HuggingFace baseline — so the two are
comparable; `prompt_tokens`/`output_tokens` are taken directly from Ollama's
counters rather than re-tokenized locally. Peak memory comes from
`GET /api/ps`, which reports the resident size (`size_vram` if GPU-resident,
otherwise `size`) of whichever model is currently loaded in the Ollama
server — this is why `loaded_model_memory_mb()` queries Ollama rather than
measuring the benchmark process itself, which only ever does a cheap HTTP
call on this side.

Results land in `results/baseline_comparison_<device>.json` alongside the
HuggingFace backend's results, same shape (per-prompt avg TTFT, avg decode
tokens/sec, peak memory, raw per-run data), so the two can be diffed
directly within the same file.

## Architecture

A single abstraction, `InferenceEngine`, is the interface every implementation —
baseline or optimized — conforms to. A request flows through it as:

```
prompt (str)
  -> tokenizer encodes it
  -> model.generate() runs on a background thread
  -> tokens stream back through TextIteratorStreamer, timestamped as they arrive
  -> a GenerationResult (text + timing data) is returned
  -> benchmark.py repeats this across prompts and runs, aggregates the
     results, and writes them to results/
```

Running `generate()` on a background thread while timestamping tokens as they
stream back on the main thread is what makes it possible to measure
time-to-first-token (TTFT) and per-token decode speed separately, rather than
only the latency of the call as a whole — the two metrics that actually
characterize an inference engine's behavior (TTFT ≈ perceived responsiveness,
decode tokens/sec ≈ throughput once streaming has started).

## Files

### `config.py`
Central configuration, imported by everything else; it does no work of its own.
- `DEVICE` / `MODEL_ID` — read from environment variables (defaulting to `cpu`
  and the Llama model), so switching device or model is a one-line change
  rather than a code change.
- `DTYPE` — fp32 on CPU (the baseline, no numerical shortcuts), fp16 once
  `DEVICE=cuda`.
- `GENERATION_DEFAULTS` — `max_new_tokens=128`, `do_sample=False` (greedy
  decoding). Greedy decoding is deterministic: the same prompt always produces
  the same output tokens, which matters once optimizations are introduced —
  it separates "this is faster" from "this is faster because it quietly
  changed the output."
- `PROMPTS` — three prompts of increasing length (short/medium/long), so
  benchmarks exercise prefill (processing the prompt) and decode (generating
  new tokens) under different loads.
- `RESULTS_DIR` — where benchmark JSON output is written.

### `engine.py`
The core abstraction: `InferenceEngine`.
- `__init__` loads the tokenizer and model via `AutoModelForCausalLM.from_pretrained`,
  moves the model to `DEVICE`, and sets it to eval mode.
- `generate(prompt, max_new_tokens)` runs `model.generate()` on a background
  thread, while the main thread iterates a `TextIteratorStreamer`, recording a
  timestamp the instant each token chunk arrives. From those timestamps it
  derives `ttft_s` (time to first token), `token_latencies_s` (gaps between
  consecutive tokens), and `decode_tokens_per_sec` (tokens generated per
  second, measured only after the first token, so TTFT doesn't skew the
  throughput figure).
- Any exception raised inside the background generation thread (e.g. an
  authentication error for a gated model) is captured and re-raised on the
  main thread, so failures surface as errors instead of a silent hang or an
  empty result.
- Returns a `GenerationResult` dataclass bundling the generated text with all
  timing data — `engine.py` itself has no side effects (no printing, no file
  I/O), so both `benchmark.py` and `main.py` can consume it differently.

### `ollama_engine.py`
`OllamaEngine` — the Ollama counterpart to `InferenceEngine`, same
`generate()` signature and `GenerationResult` return type (imported from
`engine.py` rather than duplicated), so it drops into the same measurement
pattern. Streams `/api/generate` responses the same way the HF engine streams
tokens, timestamping each chunk for TTFT/decode-speed, and reads
`prompt_tokens`/`output_tokens` directly from Ollama's own final-chunk
counters rather than recomputing them. `loaded_model_memory_mb()` queries
Ollama's `/api/ps` endpoint for the resident model size, since process-level
RSS measurement (as used for the HuggingFace baseline) would measure this
script's own HTTP client, not the model running inside Ollama's server
process.

### `benchmark.py`
The measurement harness, run against both backends in one pass. For each
configured prompt, on each backend:
1. Runs one warmup generation (discarded) — first-run latency is inflated by
   lazy framework/server initialization, so warmup keeps the timed runs
   honest.
2. Runs three timed repeats, collecting TTFT/throughput/token counts for each.
3. Measures peak memory: process RSS via `psutil` on CPU, `psutil`/
   `torch.cuda.max_memory_allocated()` on GPU for the HuggingFace backend
   (reset per prompt via `reset_peak_memory_stats()`), or
   `OllamaEngine.loaded_model_memory_mb()` for Ollama.
4. Averages the repeats per prompt.

`main()` always runs the HuggingFace baseline; it then attempts the Ollama
baseline and skips it with a warning (rather than failing the whole run) if
Ollama isn't reachable at `OLLAMA_HOST`. Both backends' results — raw
per-run data, averages, model id, device, dtype — are written together to
`results/baseline_comparison_<device>.json` (`<device>` from `config.DEVICE`,
e.g. `baseline_comparison_cpu.json` or `baseline_comparison_cuda.json`), so a
CPU run and a GPU run land in separate files instead of overwriting each
other, alongside a printed summary with both backends' numbers side by side
per prompt. Each file is the reference point every future optimization on
that device is diffed against.

### `main.py`
A minimal CLI for a single ad-hoc generation — loads the HuggingFace engine,
runs one prompt, and prints the output plus its TTFT/throughput line. Useful
for a quick check after a code change, without running the full benchmark
sweep.

### `requirements.txt`
`torch`, `transformers`, `accelerate`, `huggingface_hub`, `psutil`, `requests`.

### `results/`
Benchmark output JSON lands here as `baseline_comparison_<device>.json`
(one per `DEVICE` value used), holding both backends' results together (one
`backends` dict keyed `"huggingface"` and `"ollama"`, or just `"huggingface"`
if Ollama wasn't reachable when the sweep ran).

## Usage

```bash
pip install -r requirements.txt

python main.py --prompt "The capital of France is" --max-new-tokens 50
python benchmark.py             # CPU sweep, writes results/baseline_comparison_cpu.json

$env:DEVICE = "cuda"            # PowerShell; use export DEVICE=cuda on bash
python benchmark.py             # GPU sweep, writes results/baseline_comparison_cuda.json
```

## Roadmap

Each layer below targets a specific bottleneck in the baseline forward pass, and
each gets measured against the `huggingface` backend in
`results/baseline_comparison_cuda.json` (GPU optimization work compares
against the GPU baseline, not the CPU one) using the same engine interface:

1. **Quantization** — INT8 (per-channel absmax) and INT4 weight-only
   quantization implemented from scratch, to cut memory movement (the actual
   bottleneck — not arithmetic throughput).
2. **Custom kernels** — fused RMSNorm and a quantized INT8 GEMM in Triton,
   profiled with `torch.profiler` against the baseline's separate ops.
3. **KV cache** — a static, pre-allocated KV cache (HuggingFace's default cache
   is dynamic/growing) to cut decode-step attention from recompute to O(1)
   append.
4. **Batching** — async request batching to push GPU utilization up during
   decode.
5. **Distributed (stretch)** — tensor-parallel attention across two processes
   on one GPU, to understand communication overhead vs. scaling.

## Hardware notes

Developed against an RTX 3060 Laptop GPU (6GB VRAM). The CPU baseline runs
anywhere; once GPU optimization work starts, `DEVICE=cuda` keeps everything
within that 6GB budget.
