<h1 align="center">
  <img src="media/PocketKV_logo.png" alt="PocketKV" width="480">
</h1>

<p align="center">
  <a href="#run-it-locally">Quick start</a> &nbsp;&nbsp;
  <a href="#python-api">Python API</a> &nbsp;&nbsp;
  <a href="#benchmark">Benchmark</a> &nbsp;&nbsp;
  <a href="CONTRIBUTING.md">Contribute</a>
</p>

**PocketKV lets you use part of your SSD as memory for long prompts.**
When you run Qwen locally, the model keeps a record of the tokens it has
already processed. That record, called the KV cache, grows with every token.
PocketKV keeps the model weights on your GPU and moves older cache blocks to
your SSD.

We tried it on an **8 GB RTX 4060 Laptop GPU** with prompts of about
**32K tokens**. The KV cache took up **262 MiB of VRAM instead of 896 MiB**.
The trade-off was speed. If your whole cache already fits on the GPU, keep
it there.

> [!NOTE]
> This research preview supports Qwen2 and Qwen3 text models. We’ve tested
> **Qwen2.5-1.5B-Instruct**. Other full-attention checkpoints are
> experimental, and we’ve only checked Qwen3 with a tiny random model. We plan to support more model families in future releases.

## See it in action

Here’s a shorter run with the same 7,824-token prompt in both modes.
We ran Qwen once with the entire cache on the GPU, then again with older
blocks on the SSD. Both runs produced the same 12 tokens.

![PocketKV comparison. GPU KV storage falls from 226.08 to 115.94 MiB and decode speed falls from 31.3 to 21.1 tokens per second.](media/pocketkv-8k.gif)

The KV cache used **48.7% less VRAM**. Peak memory use across all of PyTorch
fell by **5.9%** because the model weights stayed on the GPU.

The [13-second video](media/pocketkv-8k.mp4) replays the [recorded timings](analysis/results/short-8k-timing.json)
with model loading left out. You can [inspect the raw results](analysis/results/short-8k.json)
or [try the same comparison on your GPU](#compare-on-your-gpu).

## Simulate GPU, RAM and SSD caching on a CPU

Run a 64-step synthetic workload from the checkout with Python and NumPy.
The simulator tracks block IDs in memory. The default run compares direct
SSD reads with two RAM eviction policies, least recently used (LRU) and
adaptive replacement cache (ARC). ARC uses past evictions to adjust how
much space it gives recently seen and repeatedly accessed blocks.

```sh
python -m pocketkv simulate
```

To replay a PocketKV trace, pass its NPZ file. The replay reads the
`own` array of selected blocks across steps, layers and requests.

```sh
python -m pocketkv simulate --trace selections.npz --gpu-blocks 128 --ram-blocks 512
```

Both capacities count shared cache slots across all layers and requests.
Each slot represents 16 KiB by default. Use `--block-bytes` to match the
record size for your model. Both caches start empty, with the complete
history on SSD. Each GPU miss checks RAM. An SSD read fills both caches.
The JSON reports hits, evictions, bytes read and bytes uploaded to the GPU.

The stall estimate charges one SSD batch per layer with misses and a host
transfer for each GPU miss. The default latency values are illustrative.
Supply `--ssd-profile path/to/profile.json` to fit SSD latency to an
existing PocketKV profile. The estimate covers demand reads during decode
and excludes prefill, writes, compute, prefetch and overlap. Cache byte
budgets cover block payloads only. Live inference uses the existing SSD engine.

## Run it locally

You’ll need Python 3.11 or newer, an SSD and an NVIDIA CUDA GPU.
PocketKV uses BF16 on Ampere and newer GPUs. The experimental FP16 path
for older GPUs such as the T4 uses PyTorch for prefetch prediction. The model weights still need to fit in VRAM. Inference requires
CUDA. You can run the [simulator](pocketkv/sim/) on a CPU.

- **Windows** users need the MSVC x64 C++ build tools and Windows SDK.
  PocketKV compiles the native reader the first time you use it.
- **Linux and WSL2** use Python workers by default. Choose a local filesystem
  that supports `O_DIRECT`. On WSL2, keep the cache in your Linux home directory.

### Install PocketKV

Open a terminal in the repository root and activate a fresh Python environment.
We used Python 3.12 and the CUDA 12.8 build of PyTorch. If your GPU or driver
needs a different CUDA build, adjust the first command.

```sh
python -m pip install torch==2.11.0+cu128 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -c constraints.txt .
pocketkv doctor
```

`pocketkv doctor` reports the CUDA device, inference precision and free VRAM, then writes and
reads a 4 KiB test file. It doesn’t download the model. If your shell can’t
find `pocketkv`, try `python -m pocketkv doctor`.

For the optional `io_uring` reader on Linux or WSL2, install g++, Python
headers and `liburing-dev`. Run `pocketkv doctor --backend uring` to check
that your system allows it.

### Ask your first question

The first time you generate text, PocketKV downloads about 3 GB of model
weights from Hugging Face. Future runs reuse the local copy.

```sh
pocketkv generate --prompt "Why is the sky blue?" --max-new-tokens 32
```

You can also ask about a text file or start a conversation.

```sh
pocketkv generate --file notes.txt --prompt "List the decisions in these notes."
pocketkv chat
```

Chat keeps your history in memory and processes it again with each question.
Type `/reset` to clear the conversation or `/exit` to quit.

By default, the prompt and answer share an 8,192-token limit. PocketKV
reserves 2,048 tokens per layer for older blocks and reads them on demand.
Use `--prefetch` to try reading blocks ahead of time.

### Load the weights in 4-bit

Larger models such as Qwen3-4B need about 8 GB in BF16. To quantize the
weights while they load, install the extra and add `--load-in-4bit`. The KV
cache stays in BF16. Quantized weights can change the model's answers.

```sh
python -m pip install -c constraints.txt ".[4bit]"
pocketkv generate --model Qwen/Qwen3-4B-Instruct-2507 --load-in-4bit --prompt "Why is the sky blue?"
```

In Python, pass `load_in_4bit=True` to `from_pretrained()`.

### Try adaptive block budgets

By default, each layer reads up to 128 older blocks per token. On long
prompts that can miss the passage you asked about. With `--adaptive-blocks`,
each layer picks 128, 256 or 512 blocks for every token, depending on how
spread out its block scores are.

```sh
pocketkv generate --context 32768 --adaptive-blocks --file notes.txt --prompt "What was the budget?"
```

In Python, pass `adaptive_blocks=True` to `from_pretrained()`.

| Option | What it does |
| --- | --- |
| `--quota` | Limits the largest budget to what fits in the cache. Adaptive mode defaults to 8,192 tokens per layer, or 224 MiB for the default model. The fixed mode's 2,048 tokens take 56 MiB. |
| `--top-k` | Lowers the largest budget. Without `--adaptive-blocks`, it sets a fixed budget. |
| `--coverage` | Sets the share of estimated block scores to reach before a layer stops adding blocks. The default is 0.80. Lower values read fewer blocks and miss more. |

Models other than the default start at 256 blocks because we haven't
calibrated them. This mode is experimental. We tested it on
[30 prompts near 32K tokens](analysis/README.md#adaptive-block-budgets) with one model.
It can still miss details when an answer depends on several passages. In
[variable tracking](analysis/README.md#harder-tasks), it answered eleven of
twelve prompts fully, while a fixed budget of 512 answered all twelve.

With `--coverage 0.70`, it read 79% fewer blocks than fixed 512 in
[one SSD benchmark](analysis/README.md#ssd-reads), but answered only seven of
those twelve prompts. We haven't measured SSD reads at 0.80.

### Check every token against the full history

Sparse modes can skip the block that holds your answer. With `--verify`,
PocketKV drafts up to 32 tokens from blocks on the GPU, then reads the full
history from the SSD and checks the draft with full attention. It keeps the
tokens that match and replaces the first one that doesn't.

```sh
pocketkv generate --context 32768 --verify --file notes.txt --prompt "What was the budget?"
```

In Python, pass `verify=True` to `from_pretrained()`. A poor draft costs time
instead of changing the answer. In [seven prompts near 32K tokens](analysis/README.md#verified-decoding),
it ran at 15 to 24 tokens/s with 262 MiB of KV storage on the GPU. Keeping
the whole cache on the GPU took 896 MiB and ran at 38 to 43 tokens/s.

The text can still differ from one-token-at-a-time decoding when two words
are nearly tied, because checking tokens together rounds differently. The
model can also be wrong with its full history. `--verify` chooses its own
blocks, so you can't combine it with `--adaptive-blocks`, `--top-k` or
`--prefetch`.

### Python API

```python
from pocketkv import PocketKV

with PocketKV.from_pretrained(max_context=8192, cache_tokens=2048) as model:
    print(model.generate("Explain how a KV cache works.", max_new_tokens=64))
```

Each `generate()` call starts a fresh request. You can reuse the same model
for several prompts inside the `with` block. When you leave the block,
PocketKV closes the engine and removes its temporary cache.

To use another SSD, point `cache_dir` in Python or `--cache-dir` on the
command line at an existing directory. Keep cache files private because
they contain data derived from your prompts.

### Compare on your GPU

```sh
pocketkv benchmark --context 8192 --steps 12 --configs vram ondemand --out runs/smoke.json
```

On WSL2, add `--backend uring` to match the demo. The benchmark uses a
4,096-token quota per layer. Open `runs/smoke.json` and look for
`"identical_to_vram": true` in the `ondemand` result. If the outputs differ,
the command exits with an error.

If the full cache won’t fit on your GPU, use `--configs ondemand` alone.
The comparison field will be `null` because there’s no reference run.

The benchmark removes temporary storage when it exits. Use `--kv-path` with
a new filename to choose another drive and `--keep-cache` to retain that file.
Only use `--overwrite --keep-cache` on a dedicated disposable KV file.
The JSON output replaces the file named by `--out`.

If you run into trouble, check the [local GPU guide](docs/local-gpus.md).

## Benchmark

All benchmarks use Qwen2.5-1.5B-Instruct on an 8 GB RTX 4060 Laptop GPU.

### 32K prompts

| Mode | Prompts | KV cache on the GPU | Tokens/s |
| --- | ---: | ---: | ---: |
| Everything on the GPU | 7 | 896 MiB | 38 to 43 |
| SSD with `--verify` | 7 | **262 MiB** | 15 to 24 |
| SSD with `--adaptive-blocks --coverage 0.70` | 1 | 228 MiB | 11.0 and 13.5 |
| SSD with a fixed 512 blocks | 1 | 228 MiB | 7.2 and 8.2 |

The last two rows come from a separate test that ran each mode twice. We
haven't timed adaptive mode at its default coverage of 0.80.

Verified mode used **71% less VRAM** for the KV cache. Peak memory across all
of PyTorch fell by about **13%** because the model weights stay on the GPU.

We also checked the answers. Each prompt hides a chain of five variables
that share one value, and the model has to name all five.

| Mode | Fully correct |
| --- | ---: |
| Fixed 512 blocks | 12 of 12 |
| Adaptive, default coverage | 11 of 12 |
| Adaptive, coverage 0.70 | 7 of 12 |
| Verified | 5 of 5 |

We ran verified mode only on the five prompts that adaptive mode got wrong at
one or more coverage settings. These are small tests. The
[analysis](analysis/README.md#adaptive-block-budgets) has the details, the raw
results and the cases where verified text differed from full attention.

### 16K prompts

We hid a number in 15,696 tokens of text and asked the model to find it. We ran one request at a time in BF16
on WSL2, using the native `io_uring` reader for SSD reads.

Moving older blocks to the SSD cut GPU KV storage by **74.3%**. With the
whole cache on the GPU, Qwen generated **32.8 tokens/s**. With on-demand
SSD reads, it generated **15.7 tokens/s**.

![GPU KV storage fell from 451.06 to 115.94 MiB. Peak PyTorch allocation fell from 3,568.78 to 3,182.98 MiB. Decode rates were 32.8 tokens/s in VRAM, 15.7 on demand, 17.8 adaptive, 12.8 fixed 1A and 12.7 fixed 2M.](media/benchmark-16k.svg)

Across the whole model, peak PyTorch allocation fell by **386 MiB (10.8%)**.
The weights stay on the GPU, and longer prompts need more space for the
block index and the initial pass over the text.

All four SSD modes produced the same 48 tokens as the GPU reference.
We also [checked the logits](analysis/results/wsl-verification.json) and
found a bit-for-bit match at every step. Both runs used sparse attention.
Switching to dense attention can change the answer.

Did prefetching help? Both fixed predictors slowed decoding. Adaptive
prefetching switched itself off after three trials. It left 77 reads unused, compared
with 4,324 for fixed 1A. Since it spent most of the run reading on demand,
we can’t credit prefetching for the higher rate of 17.8 tokens/s.

You can review the [raw measurements](analysis/results/wsl-16k.json) or
read about the [Windows tests and earlier 30K run](analysis/README.md).

### Reproduce the 16K run

We used `niah_single` with seed 0, a 16K context target and a 4,096-token
quota per layer. Decode timings exclude prefill, SSD writes and the first
two decode steps. Run the commands from the repository root.

On Linux or WSL2, use the native reader for both timing and verification.

```sh
python -m pocketkv.store.bench --backend uring --context 16384 --steps 48 --out runs/wsl.json
python -m analysis.verify --backend uring
```

On Windows, run the same workload with overlapped I/O.

```bat
python -m pocketkv.store.bench --backend overlapped --context 16384 --steps 48 --out runs/windows.json
python -m analysis.verify --backend overlapped
```

The verifier checks tokens and logits separately from the timed run.
These longer checks are optional. See [the test guide](CONTRIBUTING.md)
for offline CPU tests and hardware-specific verification.

## How the cache works

PocketKV splits the cache into blocks of 16 tokens. When you send a prompt,
[the engine](pocketkv/store/engine.py) processes one layer at a time. It
keeps the first four blocks, the last four full blocks and any unfinished
block on the GPU. It writes the rest to the SSD.

As Qwen generates each token, [the block index](pocketkv/index/quest.py)
uses each block’s minimum and maximum key values to rank older blocks.
Each layer picks up to 128 of them, or up to 512 with
`--adaptive-blocks`. PocketKV fetches any missing blocks
into a shared GPU cache. Prefetching can start a read early, but each layer
still decides which blocks to use.

| Mode | How it reads older blocks |
| --- | --- |
| `vram` | Keeps the full KV cache on the GPU for comparison. |
| `ondemand` | Reads a block when a layer selects it and the cache misses. |
| `auto` | Tries one-layer lookahead and switches it off if decode times don't improve enough. |
| `1Ax1` | Predicts one layer ahead from the current layer's input. |
| `2Mx1` | Predicts two layers ahead from the state just before the current layer's MLP. |

`--quota` sets the GPU cache budget in tokens per layer per request. Use a
multiple of 16 with at least 2,048 tokens for the default block settings.

In the benchmark, `--prefetch-limit` caps speculative reads per layer per
request. It defaults to eight. Set it to zero to disable prefetching.
To try the fused CUDA predictor on the tested setup, install
`python -m pip install -c constraints.txt ".[cuda]"`. Use `--torch-predictor`
to run the benchmark with the PyTorch implementation.

<details>
<summary>Build the native reader manually</summary>

Run `python -m pocketkv.store.native` to compile the extension into
`~/.cache/pocketkv`. On Linux, set `LIBURING_PREFIX` if you already have a
local liburing installation. On Ubuntu you can also unpack the packages
into the default cache without root access.

```bash
mkdir -p ~/.cache/pocketkv/liburing
(cd ~/.cache/pocketkv/liburing && apt-get download liburing-dev liburing2 &&
    for f in *.deb; do dpkg-deb -x "$f" .; done)
```

</details>

<details>
<summary>Record traces and run the simulator</summary>

The [simulator](pocketkv/sim/) estimates performance from recorded block
selections. The charts above use measurements from the live engine.

1. Install plotting support with `python -m pip install -e ".[plot]"`. Set
   `POCKETKV_TRACES` or use the default `~/pocketkv_traces` directory.
2. Put `haystack/books.txt` or `haystack/pg*.txt` under that directory.
   Run `bash scripts/phase1_traces.sh` to record and analyze traces.
3. Generate `profile_q15b.json` with the [GPU profiler](pocketkv/trace/profile.py)
   and `ssd_profile_windows_cool.json` and `ssd_profile_windows_hot.json` with
   the [Windows SSD profiler](pocketkv/trace/ssd_profile.py). Place all three
   files in the trace directory. For one CPU replay use `python -m analysis.replay`
   with the same trace directory or supply `--root` to override it. The full sweep is optional
   and runs with `python -m pocketkv.sim.run` using one CPU worker by default.

</details>

## Contributing

If you try PocketKV on another GPU, we’d like to hear how it went. A short
benchmark or a setup error can help the next person with the same hardware.
The [contribution guide](CONTRIBUTING.md) explains what to include in a
hardware report and how to submit a fix. Please follow the
[security reporting guide](SECURITY.md) for sensitive issues.

## Research and license

The design draws on MFlashKV, Quest, Janus and SolidAttention. Evaluation uses
locally generated RULER-style tasks. [Analysis](analysis/README.md) separates
replay estimates, measured performance and output quality.

PocketKV is available under the [Apache 2.0 license](LICENSE).
Model weights are downloaded separately.
