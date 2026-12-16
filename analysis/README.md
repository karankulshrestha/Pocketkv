# PocketKV benchmark results

## Short local comparison

[The 8K run](results/short-8k.json) used WSL2, io_uring and Qwen2.5-1.5B-Instruct
on an 8 GB RTX 4060 Laptop GPU. The first two decode steps were excluded,
leaving nine timed steps. The [video](../media/pocketkv-8k.mp4) uses the
[recorded events](results/short-8k-timing.json) to replay both requests.
The model was already cached locally. Request times include prefill and writes.

| Mode | GPU KV MiB | Peak allocation MiB | Request seconds | Decode tokens/s |
| --- | ---: | ---: | ---: | ---: |
| Sparse VRAM | 226.08 | 3335.65 | 2.051 | 31.3 |
| On demand | 115.94 | 3138.13 | 1.837 | 21.1 |

The VRAM reference ran first. Initialization and warm-up can dominate a
short request. Both modes produced the same 12 tokens and scored 1.0 on
this single needle task. The result does not establish an end-to-end speedup
or the maximum context that fits the GPU.

## CPU replay

The [single-trace replay](results/replay-16k.json) models 62 steps using a
saved 16K natural-text trace and a measured SSD profile. Mean simulated
stall per step was 8.51 ms on demand, 5.48 ms for fixed 1A and 5.67 ms for
the simulator's adaptive policy. The simulator assumes overlapping prediction
and uses a different adaptive policy from the engine. Live measurements
below include scheduling and prediction costs. Run `python -m analysis.replay`
after preparing the inputs described in the [README](../README.md).

## Sparse attention quality

Earlier local natural-text traces used four samples per task and length.
Mean string-match scores were 1.0 for both single and multikey retrieval
at 16K and 30K in both modes. Variable tracking averaged 0.90 dense and
0.95 sparse at 16K, then 0.95 dense and 0.80 sparse at 30K. These small
samples are exploratory. Dense and sparse generation had different step
limits and both were scored only up to the first EOS. Raw text traces stay
local. Recreate the workload with your own text via `scripts/phase1_traces.sh`.

## Longer runs

The bounded cache reduced retained KV memory and preserved the tested
sparse model's output. Fixed prefetch still cost more than on-demand
reads in the 16K WSL run.

## GPU memory

| Target | Actual prompt | VRAM KV | Offloaded GPU KV | Peak allocation, VRAM | Peak allocation, offloaded |
|---|---:|---:|---:|---:|---:|
| [16K](results/wsl-16k.json) | 15,696 | 451.06 MiB | 115.94 MiB | 3,568.78 MiB | 3,182.98 MiB |
| [30K, earlier bounded engine](results/earlier-wsl-30k.json) | 29,448 | 842.62 MiB | 115.94 MiB | 4,098.39 MiB | 3,315.36 MiB |

Both runs used the same 4,096-token quota. Retained KV includes the sink,
tail and demand pool. Peak PyTorch allocations also include model weights,
the block index and temporary tensors. The 30K measurement predates the
native cache manager and adaptive policy. It covers 32 generated tokens.

## WSL2 results

Qwen2.5-1.5B-Instruct on the RTX 4060 Laptop GPU, BF16, batch 1, 15,696 prompt
tokens, 48 generated tokens, 4,096-token quota per layer and eight speculative
reads per request per layer. The latency average omits the first two decode
calls, prefill and write-back. Read counters cover all 47 decode calls.

| Mode | Mean ms/step | Tokens/s | Total block reads | Unused reads | Early GPU copies used |
|---|---:|---:|---:|---:|---:|
| VRAM | 30.48 | 32.8 | 0 | 0 | 0 |
| On demand | 63.75 | 15.7 | 27,393 | 0 | 0 |
| Adaptive | 56.17 | 17.8 | 27,470 | 77 | 160 |
| Fixed 1A | 77.85 | 12.8 | 31,717 | 4,324 | 5,501 |
| Fixed 2M | 79.02 | 12.7 | 32,232 | 4,839 | 4,656 |

Adaptive mode switched to demand-only after three trial steps. Its lower
mean includes a lower observed I/O wait than the on-demand run. Since both
ran the same policy for most steps, the difference does not demonstrate a
repeatable prefetch speedup. Adaptive mode avoided 98.2% of the unused
reads incurred by fixed 1A. All modes matched the reference tokens. A
[separate WSL verification](results/wsl-verification.json) matched all 48
tokens and 7,292,928 logit values bit for bit per SSD mode.

## Windows

The [Windows run](results/windows-16k.json) also matched every reference token and
disabled prediction after six active steps. It recorded 101 unused speculative
reads versus 3,901 for fixed 1A. GPU clocks changed during the run. The VRAM
baseline measured 180.70 ms per step. These timings are unsuitable for
attributing changes to code.

## Implementation notes

* [Native cache](../pocketkv/store/cache.hpp) handles membership, recency,
  eviction, speculative filtering and mapping of misses to staging slots.
  Python still coordinates the layer loop and passes block IDs to C++.
* [CUDA prediction](../pocketkv/store/predict.cu) fuses BF16 conversion,
  choice of min or max, dot products and reduction over heads. Exact
  demand selection still uses PyTorch. The fused predictor has a PyTorch
  fallback. Projection, RoPE and ranking remain separate.
* [Transfers](../pocketkv/store/ssd_kv.py) use a CUDA copy stream for
  ready speculative reads. An event orders consumption on the compute
  stream. Early copies temporarily use additional GPU memory without
  evicting demand slots. Counters establish that copies were issued early,
  without measuring the amount of physical overlap.
* [Adaptive mode](../pocketkv/store/adaptive.py) uses prediction rank
  and recent usefulness as confidence signals. It compares measured
  step times including prediction and scheduling. Thresholds are initial
  heuristics, and the decision resets on each new request.
