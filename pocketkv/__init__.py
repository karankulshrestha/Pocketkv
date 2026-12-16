"""PocketKV provides SSD-backed sparse KV caching and optional lookahead."""

# Stable order used by trace files and the simulator. A is the layer input,
# M is the pre-MLP residual, and the number is the lookahead distance.
TAPS = tuple(f"{d}{t}" for d in (1, 2, 3, 4) for t in ("A", "M"))

DEFAULT_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"


def __getattr__(name):
    # Keep the trace simulator usable without importing torch or Transformers.
    if name == "PocketKV":
        from pocketkv.api import PocketKV
        return PocketKV
    raise AttributeError(name)
