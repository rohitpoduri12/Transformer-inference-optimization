import config
from engine import GenerationResult


class OptimizedInferenceEngine:
    """Custom-optimized inference engine.

    Same interface as InferenceEngine (engine.py) so it benchmarks against
    the same baseline. Fill in each optimization layer here -- quantization,
    custom kernels, static KV cache, batching -- per the Roadmap in README.md.
    """

    def __init__(self, model_id: str = config.MODEL_ID, device: str = config.DEVICE, dtype=config.DTYPE):
        pass

    def generate(self, prompt: str, max_new_tokens: int = None) -> GenerationResult:
        pass
