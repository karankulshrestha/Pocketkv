# Contributing to PocketKV

Hardware reports, small fixes, documentation and reproducible measurements
are all welcome. You can contribute without a GPU.

## Share a GPU result

1. Run `pocketkv doctor`. Use the same backend and SSD as your benchmark.
2. Run the [short comparison](README.md#compare-on-your-gpu) once if your
   device has room for the model. Stop if the system is too warm.
3. Open a GitHub issue using **Hardware compatibility report** or **GPU,
   setup or correctness issue**. Include the commit, redacted diagnostics,
   command, driver, filesystem, model, available VRAM and result rows.
   Include failures and skips. A null comparison means no reference ran.

Keep private paths, prompts, API keys, model files and cache data out of
issues and commits. Follow [SECURITY.md](SECURITY.md) for sensitive reports.

## Develop locally

Fork the repository, create a branch and use Python 3.12. Install a compatible
PyTorch build as shown in the README. A CPU-only build works for the offline
suite. Windows storage tests require the MSVC and SDK setup in the README.

```sh
python -m pip install -c constraints.txt -e ".[test]" ruff build
python -m ruff check .
python -m pytest -q -m "not gpu"
python -m build
```

On Linux set `POCKETKV_TEST_URING=1` to include the native reader when
available. For a quick CPU-only simulator check run
`python -m pytest -q tests/test_simulator.py`. GPU tests are optional and
can download weights. Run `python -m pytest -q -m gpu` only on an appropriate
machine. Use `python -m analysis.verify` from the checkout for a longer logit
comparison. The test suite and verification scripts have different costs.

## Submit a fix

Start with a failing regression test when practical. Keep one change per
pull request and explain which hardware you used. Match prompt length,
model, quota, backend and seed when reporting performance. Include token
agreement, peak allocation, request time and decode rate. Label simulation
results separately. Review other contributors' work respectfully and avoid
personal remarks.

Useful first contributions include tests on other BF16 GPUs, native Linux
reports, more quality evaluations and better error messages. Contributors
retain attribution for their work. Submit only changes you can share under
the [project license](LICENSE).
