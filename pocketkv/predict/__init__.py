"""Trained per-layer block predictors built from recorded selection traces.

MFlashKV (arXiv 2612.09588) removes prediction error by training the model
itself: layer l's indexer reads layer l-2's pre-MoE state and its Top-k output
is the final read set (Sec. 5.1), adapted with a KL distillation loss (Sec. 5.5).
PocketKV runs untrained checkpoints, so this package trains the closest offline
equivalent: one small MLP per layer that re-ranks the union of the recorded
lookahead tap predictions (1A..4M, the same states MFlashKV taps) into the
layer's actual top-k read set. A prefetch engine consumes the head's output as
"the blocks to fetch that are not already cached" (see `uncached`).

  python -m pocketkv.predict.train --traces ~/pocketkv_traces/natural \
      --out ~/pocketkv_traces/predictors
"""
from pocketkv.predict.model import (BlockHead, HeadConfig, Sample, build_samples,
                                    candidate_order, features_for, load_predictors,
                                    recall_at, rank_taps, save_predictors, uncached)

__all__ = ["BlockHead", "HeadConfig", "Sample", "build_samples", "candidate_order",
           "features_for", "load_predictors", "recall_at", "rank_taps", "save_predictors",
           "uncached"]