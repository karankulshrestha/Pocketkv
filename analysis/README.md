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

## Adaptive block budgets

We hid one number at three depths in a 32,736-token prompt and asked
Qwen2.5-1.5B-Instruct to find it. All runs kept the KV cache in VRAM on the
RTX 4060 Laptop GPU. Mean blocks are per layer and decode step, averaged
over the three prompts.

| Budget | Mean blocks | Depth 0.15 | Depth 0.50 | Depth 0.81 |
| --- | ---: | --- | --- | --- |
| [Fixed 128](results/fixed-32k.json) | 128 | not run | not run | missed |
| [Fixed 256](results/fixed-32k.json) | 256 | found | found | missed |
| [Fixed 512](results/fixed-32k.json) | 512 | found | found | found |
| [Adaptive, coverage 0.35](results/adaptive-32k.json) | 128.1 | found | found | missed |
| [Adaptive, coverage 0.55](results/adaptive-32k.json) | 147.0 | found | found | missed |
| [Adaptive, coverage 0.70](results/adaptive70-32k.json) | 215.4 | found | found | found |
| [Adaptive, coverage 0.75](results/adaptive-32k.json) | 258.2 | found | found | found |
| [Adaptive, coverage 0.90](results/adaptive-32k.json) | 468.7 | found | found | found |

Coverage 0.75 matched the fixed 512 budget on these prompts with about half
the blocks. It narrowly missed our target of averaging under 256. We chose
0.75 from these same prompts, so we compared it with 0.70 on
[nine new ones](results/control-32k.json), with three seeds at the same
three depths.

Adaptive mode also ranks blocks differently. It normalizes scores within
each attention head, while fixed budgets rank by the highest raw score. The
second row below uses the normalized ranking with a fixed budget, to
separate the two changes.

| Budget | Mean blocks | Found |
| --- | ---: | ---: |
| Fixed 256, raw ranking | 256.0 | 7/9 |
| Fixed 256, normalized ranking | 256.0 | 8/9 |
| Fixed 512, raw ranking | 512.0 | 9/9 |
| Adaptive, coverage 0.70 | 228.5 | 9/9 |
| Adaptive, coverage 0.75 | 276.0 | 9/9 |

Coverage 0.70 matched fixed 512 with 55% fewer blocks. Every miss was at
depth 0.81. The fixed and adaptive results differ by only one or two
prompts, so this is early evidence and not a measured accuracy gain. We
then ran 0.70 on the first three prompts. It found all three.

### Harder tasks

We then tried two harder tasks at about 32K tokens, with
[six prompts each](results/tasks-32k.json). Multi-key retrieval hides three
similar numbers alongside the right one. Variable tracking asks for all five
names in a chain of assignments. Scores are the mean share of expected
answers found.

| Budget | Multi-key score | Multi-key blocks | Tracking score | All five names | Tracking blocks |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full attention | 1.00 | | 1.00 | 6/6 | |
| Fixed 256 | 1.00 | 256.0 | 0.83 | 3/6 | 256.0 |
| Fixed 512 | 1.00 | 512.0 | 1.00 | 6/6 | 512.0 |
| Adaptive, coverage 0.70 | 1.00 | 153.0 | 0.93 | 4/6 | 153.9 |

Adaptive mode missed one name in each of two tracking prompts that fixed 512
answered fully. It beat fixed 256 with fewer blocks, but it didn't match
fixed 512 here.

We then raised the coverage on variable tracking and added
[six new prompts](results/coverage-32k.json), for twelve in total.

| Budget | Mean blocks | All five names |
| --- | ---: | ---: |
| Fixed 512 | 512.0 | 12/12 |
| Adaptive, coverage 0.70 | 153.3 | 7/12 |
| Adaptive, coverage 0.75 | 172.6 | 10/12 |
| Adaptive, coverage 0.80 | 200.6 | 11/12 |
| Adaptive, coverage 0.90 | 300.5 | 11/12 |

Coverage 0.80 came within one prompt of fixed 512 with 61% fewer blocks.
Going to 0.90 added blocks without fixing the last miss. Single-number
prompts use more blocks at the same coverage, averaging 271.5 at 0.75, so
0.80 would likely exceed 256 there. We haven't run that case. We made 0.80
the default because it missed fewer tracking answers.

### SSD reads

The runs above kept the cache in VRAM. To measure SSD reads, we ran the
benchmark on WSL2 with io_uring, a 31,392-token prompt and an 8,192-token
quota for both budgets. We ran each SSD mode twice, in the order fixed,
adaptive, adaptive, fixed. [All six rows](results/ssd-32k.json) found the
number.

| Budget | Mean blocks | SSD block reads | I/O wait, ms/step | SSD tokens/s | VRAM tokens/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fixed 512 | 512.0 | 129,697 | 62.8, 45.6 | 7.2, 8.2 | 33.3 |
| Adaptive, coverage 0.70 | 214.6 | 27,364 | 14.0, 13.7 | 11.0, 13.5 | 26.3 |

Adaptive mode read 79% fewer blocks, and its slower SSD run still beat the
faster fixed one. Reads fell more than the mean budget did because smaller
selections also hit the GPU cache more often, 85% of the time against 71%.
Both SSD runs with a VRAM reference matched its tokens exactly.

With the whole cache in VRAM, adaptive mode was slower in our single run.
Choosing a budget adds work to every layer, and there are no reads to save.

This is one prompt with 32 generated tokens. The benchmark keeps generating
after the answer ends, so the counts include that text. A
[CPU test](../tests/test_adaptive_engine.py) with a small random model also
confirms that SSD and in-memory decoding pick the same budgets and produce
identical logits.

## Verified decoding

[Verified mode](../pocketkv/store/verified.py) drafts from 512 blocks on the
GPU and checks each draft against the full history on the SSD. We compared it
with full attention in VRAM on WSL2 with io_uring. The tracking prompts are
the five where adaptive mode missed a name at some coverage. The text
prompts ask for long answers about book passages.
[The raw results](results/verify-32k.json) include every token.

| Prompt | Correct | Same tokens as full attention | Checks | Draft tokens kept | Verified tokens/s | VRAM tokens/s |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Tracking, seed 2 | 5/5 names | yes | 2 | 27/27 | 21.0 | 38.0 |
| Tracking, seed 3 | 5/5 names | yes | 2 | 26/26 | 19.8 | 43.0 |
| Tracking, seed 10 | 5/5 names | yes | 2 | 24/24 | 23.5 | 42.1 |
| Tracking, seed 11 | 5/5 names | yes | 3 | 25/31 | 18.5 | 37.8 |
| Tracking, seed 12 | 5/5 names | yes | 2 | 25/25 | 22.8 | 41.5 |
| Text 0 | not scored | until token 10 | 7 | 120/175 | 20.0 | 41.6 |
| Text 1 | not scored | until token 41 | 14 | 113/228 | 14.9 | 42.9 |

GPU KV storage was 261.7 MiB, including one layer of working space, against
896 MiB for the full cache. Peak PyTorch allocation fell from about 4,052 to
3,506 MiB. Each check reads about 0.9 GiB. Reads mostly overlap with drafting
and earlier layers, so the decoder waited on the SSD for under 0.4 seconds
per prompt. Prompt processing took 7 to 17 seconds, against about 7 in VRAM,
because it also writes the history to the SSD.

Both text answers split from full attention where the top words nearly tied.
In the first, the two logits were 0.125 apart, the smallest BF16 step at that
size, and became equal when scored in a batch. In the second they were 0.25
apart with a third word close behind. A single batched pass didn't reproduce
that one, so rounding is the likely cause and not a confirmed one.

A third text prompt didn't run within the time limit.
[CPU tests](../tests/test_verified.py) in FP32 match full attention token for
token, including when every draft is deliberately wrong.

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
