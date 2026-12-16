<h1 align="center">
  <img src="media/PocketKV_logo.png" alt="PocketKV" width="480">
</h1>

<h2 align="center">SSD-backed KV caching for local Qwen inference</h2>

**Research preview · Apache 2.0 · Python 3.11+ · NVIDIA CUDA · Windows / Linux / WSL2**

**PocketKV** gives you more room for long documents, source code and chat
history when running an LLM locally. It keeps the model weights on your GPU
and moves older parts of the KV cache to your SSD as the context grows.

> [!NOTE]
> PocketKV currently supports only Qwen2-based models. We’ve tested **Qwen2.5-1.5B-Instruct**.
> Other full-attention Qwen2 checkpoints are experimental. We plan to add support for more model families in future releases.

On an **8 GB RTX 4060 Laptop GPU** with 15,696 tokens of context, PocketKV
cut GPU memory for the KV cache by **74.3%**, from 451 MiB to 116 MiB.
All 48 generated tokens matched the sparse GPU baseline.

[Try it on your GPU](#run-it-locally) · [Python API](#python-api) · [Benchmarks](#benchmark) · [Contribute](CONTRIBUTING.md)

## Watch the short comparison

[![Watch the 13-second comparison. GPU KV storage dropped from 226.08 to 115.94 MiB. Decode dropped from 31.3 to 21.1 tokens per second.](media/pocketkv-8k.png)](media/pocketkv-8k.mp4)

**[Play or download the MP4](media/pocketkv-8k.mp4)** · [Raw measurements](analysis/results/short-8k.json) · [Recorded timing](analysis/results/short-8k-timing.json)

The video replays measured request timings with model loading omitted. On one
7,824-token prompt, both modes generated the same 12 tokens. On-demand SSD
reads saved **48.7% of GPU KV storage** and **5.9% of peak PyTorch allocation**.
Decode was slower. This short run checks that offloading works. Use repeated
runs with longer outputs before comparing performance on your own machine.

## Run it locally

The Python package and command are both named `pocketkv`.
Install from this checkout in a fresh Python 3.12 environment.

| Component | Supported path |
| --- | --- |
| Model | Qwen/Qwen2.5-1.5B-Instruct, BF16, greedy decoding. Other full-attention Qwen2 checkpoints are experimental. |
| GPU | NVIDIA CUDA with native BF16. Verified on an RTX 4060 Laptop GPU with 8 GB. Weights must fit on the GPU. |
| Windows | MSVC x64 C++ build tools and Windows SDK. The overlapped reader compiles on first use. |
| Linux and WSL2 | Python workers and a local SSD filesystem with `O_DIRECT`. Keep the cache under the Linux home directory in WSL2. |
| Optional Linux reader | For `--backend uring`, install g++, Python headers and liburing-dev on a system with io_uring enabled. |

The commands below use the CUDA 12.8 build tested here. Select a compatible
PyTorch build for your driver and GPU. CPU-only inference, Apple Silicon and
ROCm are outside the tested engine. The simulator runs on CPU.

```sh
python -m pip install torch==2.11.0+cu128 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -c constraints.txt .
pocketkv doctor
```

`doctor` checks CUDA, native BF16, available VRAM and a 4 KiB storage
round-trip. It doesn't download a model. Run `pocketkv doctor --backend uring`
to check the optional Linux reader. If the CLI is outside your PATH, use
`python -m pocketkv` in place of `pocketkv`.

The first generation downloads about 3 GB of model weights. Start small.

```sh
pocketkv generate --prompt "Why is the sky blue?" --max-new-tokens 32
pocketkv generate --file notes.txt --prompt "List the decisions in these notes."
pocketkv chat
```

Chat retains the conversation in memory and recomputes its prompt each turn.
Use `/reset` to clear history and `/exit` to quit. The default text interface
uses an 8,192-token context including the answer, a 2,048-token cache quota
per layer, and on-demand reads. Add `--prefetch` for experimental adaptive
prediction. Install `python -m pip install -c constraints.txt ".[cuda]"` for
the optional CUDA predictor on the tested CUDA stack.

### Python API

```python
from pocketkv import PocketKV

with PocketKV.from_pretrained(max_context=8192, cache_tokens=2048) as model:
    print(model.generate("Explain how a KV cache works.", max_new_tokens=64))
```

Each call starts a new request. Use one engine per caller and close it before
opening another on a small GPU. Set `cache_dir` in Python or `--cache-dir` in
the CLI to an existing directory on the desired SSD. Temporary KV files are
removed on normal exit. Avoid sharing cache files because they contain
prompt-derived data.

### Compare on your GPU

```sh
pocketkv benchmark --context 8192 --steps 12 --configs vram ondemand --out runs/smoke.json
```

Add `--backend uring` on WSL2 to match the video. The benchmark uses a
4,096-token quota by default. Check `identical_to_vram` on the SSD row.
Mismatches produce a nonzero exit. If the reference won't fit, use
`--configs ondemand` alone. Agreement then reads `null`.

The benchmark removes temporary storage when it exits. Use `--kv-path` with
a new filename to choose another drive and `--keep-cache` to retain that file.
Only use `--overwrite --keep-cache` on a dedicated disposable KV file.
The JSON output replaces the file named by `--out`.

See [troubleshooting and limitations](docs/local-gpus.md) for setup problems
and [how to report your GPU results](CONTRIBUTING.md) to help expand coverage.

## Benchmark

Qwen2.5-1.5B-Instruct · BF16 · batch size 1 · WSL2 · native `io_uring` reads

The trade-off is speed. With the full cache in VRAM, Qwen generated
**32.8 tokens/s**. Reading blocks from SSD on demand brought that down to
**15.7 tokens/s**. If the full context already fits comfortably in VRAM,
keep the cache there.

![GPU KV storage fell from 451.06 to 115.94 MiB. Peak PyTorch allocation fell from 3,568.78 to 3,182.98 MiB. Decode rates were 32.8 tokens/s in VRAM, 15.7 on demand, 17.8 adaptive, 12.8 fixed 1A and 12.7 fixed 2M.](media/benchmark-16k.svg)

Each mode used the same needle-in-a-haystack test (`niah_single`, seed 0,
16K context target). The SSD cache budget was 4,096 tokens per layer.
Decode timings exclude prefill, SSD writes and the first two decode steps.

**Memory.** Peak PyTorch allocation fell by **386 MiB (10.8%)**. The model weights
still occupy VRAM, and the block index and prefill workspace grow with
context length.

**Prefetch.** Both fixed predictors slowed decoding. Adaptive mode turned
prefetch off after three trial steps and left 77 reads unused, down from
4,324 with fixed 1A. It spent most of the run reading on demand, so the
17.8 tokens/s result tells us little about the benefit of prefetching.

**Output.** All four SSD modes matched the sparse VRAM reference on all 48
tokens. A separate check found bit-for-bit identical logits at every step.
Both sides used sparse attention. Dense attention may give different results.

[Benchmark data](analysis/results/wsl-16k.json) ·
[Verification data](analysis/results/wsl-verification.json) ·
[Windows results, earlier 30K run and methodology](analysis/README.md)

### Reproduce the 16K run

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

During prefill, [the engine](pocketkv/store/engine.py) processes one layer
at a time and writes older KV blocks to SSD. It keeps the first four blocks,
the last four full blocks and the current partial block on the GPU.

During decoding, [the block index](pocketkv/index/quest.py) uses the
minimum and maximum key values in each block to rank the history. Each
layer selects up to 128 blocks of 16 tokens each. The engine reads missing
blocks into a shared GPU cache. Prefetch changes when a read starts.
The layer still makes its own final selection.

| Mode | How it reads older blocks |
| --- | --- |
| `vram` | Keeps the full KV cache on the GPU for comparison. |
| `ondemand` | Reads a block when a layer selects it and the cache misses. |
| `auto` | Tries one-layer lookahead and switches it off if decode times don't improve enough. |
| `1Ax1` | Predicts one layer ahead from the current layer's input. |
| `2Mx1` | Predicts two layers ahead from the state just before the current layer's MLP. |

`--quota` sets the GPU cache budget in tokens per layer per request. Use a
multiple of 16 with at least 2,048 tokens for the default block settings.

`--prefetch-limit` caps speculative reads per layer per request. It defaults
to eight. Set it to zero to disable prefetching, or use `--torch-predictor`
to run the predictor without the fused CUDA kernel.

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

## Research and community

The design draws on MFlashKV, Quest, Janus and SolidAttention. Evaluation uses
locally generated RULER-style tasks. [Analysis](analysis/README.md) separates
replay estimates, measured performance and output quality.

See [contributing](CONTRIBUTING.md), [security reporting](SECURITY.md) and
the [Apache 2.0 license](LICENSE). Model weights are downloaded separately.
