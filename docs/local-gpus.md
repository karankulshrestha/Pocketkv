# Running PocketKV on your GPU

Start with `pocketkv doctor`. It reports the CUDA device and inference precision and tests
one small SSD write and read without loading model weights. A pass confirms
those operations work. Actual context capacity depends on the model, GPU,
other applications, PyTorch kernels, storage and workload.

## Choose a workload

| Goal | Starting point |
| --- | --- |
| Check installation | `pocketkv doctor` |
| Test basic generation | `pocketkv generate --context 2048 --prompt "What is 2+2?" --max-new-tokens 8` |
| Exercise SSD reads | `pocketkv benchmark --context 4096 --steps 8 --quota 2048 --configs vram ondemand --out runs/check.json` |
| Use a different SSD | `pocketkv doctor --cache-dir /path/to/ssd`, then use the same directory for generation |
| Investigate a mismatch | Keep the seed, model, backend, context and quota fixed. Compare `vram ondemand` before testing prefetch. |

The tested Qwen checkpoint supports 32,768 positions. Leave space for the
answer and chat template. The model stays in VRAM. Dense prefill, the block
index and GPU copies require additional memory. For the tested model the KV
file reserves roughly 28 KiB per token per request, about 224 MiB at 8,192
positions. The GPU quota limits the shared history pool. The fixed prefix,
recent tokens, index and transient buffers are additional.

Use short prompts and batch size one first. If the GPU fits the full cache,
VRAM decoding is usually faster. Keep benchmarks brief on a warm laptop.
The published timings come from a single machine. No thermal governor is
built into the CLI.

## Troubleshooting

| Symptom | What to try |
| --- | --- |
| CUDA unavailable | Run `nvidia-smi` and check `python -c "import torch; print(torch.__version__, torch.version.cuda)"`. Install a CUDA build in the same environment as the CLI. |
| FP16 on a T4 | Expected. Compare GPU and SSD modes at the same precision. Run `python -m analysis.verify` to check for nonfinite logits and output differences. |
| Out of memory | Close competing GPU applications. Reduce context, generation length and batch. Use quota 2048, on-demand mode and a smaller prompt. Weights alone can exceed available memory. |
| Windows compilation fails | Install MSVC x64 build tools, Windows SDK and Python headers. Reinstall with the constraints file. Run `python -m pocketkv.store.native` to see compiler output. |
| Linux direct I/O fails | Try a local SSD directory supporting direct I/O. In WSL2 use Linux home instead of a mounted Windows drive. |
| io_uring denied or absent | Select `--backend python`. The default Linux backend still requires direct I/O. |
| CUDA predictor fails | Omit `--prefetch` for text generation or use `--torch-predictor` for a benchmark. |
| Unexpected keyword dtype | Check the active Python environment and reinstall from the project root with `python -m pip install -c constraints.txt .`. |
| Failed SSD read | Stop the request and fix the storage error. Start a new generation or reset the low-level engine before retrying. |

## Scope

The public API runs one greedy conversation at a time. It does not support
arbitrary Hugging Face architectures, quantized weights, padding masks,
streaming or concurrent requests on the same instance. Sparse selection can
affect quality even when the SSD and GPU modes agree exactly. Check important
answers against your source material.
