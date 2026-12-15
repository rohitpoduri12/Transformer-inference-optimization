import argparse

import config
from engine import InferenceEngine


def main():
    parser = argparse.ArgumentParser(description="Run a single generation with the baseline inference engine.")
    parser.add_argument("--prompt", default=config.PROMPTS["short"])
    parser.add_argument("--max-new-tokens", type=int, default=config.GENERATION_DEFAULTS["max_new_tokens"])
    args = parser.parse_args()

    print(f"Loading {config.MODEL_ID} on {config.DEVICE} ({config.DTYPE})...")
    engine = InferenceEngine()

    result = engine.generate(args.prompt, max_new_tokens=args.max_new_tokens)

    print(f"\nPrompt: {result.prompt}")
    print(f"Output: {result.generated_text}")
    print(
        f"\nprompt_tokens={result.prompt_tokens}  output_tokens={result.output_tokens}  "
        f"ttft={result.ttft_s * 1000:.1f}ms  decode={result.decode_tokens_per_sec:.2f} tok/s  "
        f"total={result.total_time_s:.2f}s"
    )


if __name__ == "__main__":
    main()
