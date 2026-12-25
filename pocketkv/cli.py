"""Run diagnostics, generate text or benchmark PocketKV."""
import argparse
import sys
from pathlib import Path

from pocketkv import DEFAULT_MODEL


def add_block_arguments(parser):
    parser.add_argument("--adaptive-blocks", action="store_true",
                        help="choose historical block count per layer and token (default quota 8192)")
    parser.add_argument("--top-k", type=int, help="fixed history blocks or maximum for adaptive mode")
    parser.add_argument("--coverage", type=float, help="target fraction of estimated block scores in adaptive mode")


def add_model_arguments(parser):
    parser.add_argument("--load-in-4bit", action="store_true", help="quantize the weights with bitsandbytes")


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["simulate"]:
        from pocketkv.sim.hierarchy import main as simulate
        return simulate(argv[1:])
    from pocketkv.store.native import DEFAULT_BACKEND, NATIVE_BACKEND
    parser = argparse.ArgumentParser(prog="pocketkv", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("benchmark", help="compare sparse VRAM and SSD decode")
    commands.add_parser("simulate", help="replay GPU, RAM and SSD demand on CPU")
    for name, desc in (("doctor", "check GPU and storage without loading weights"),
                       ("generate", "answer one prompt or read a UTF-8 file"),
                       ("chat", "interactive conversation, /reset clears history, /exit quits")):
        sub = commands.add_parser(name, help=desc)
        sub.add_argument("--backend", choices=sorted({DEFAULT_BACKEND, NATIVE_BACKEND}), default=DEFAULT_BACKEND)
        sub.add_argument("--cache-dir", type=Path, default=Path.home(), help="existing directory on an SSD")
        if name == "doctor":
            continue
        sub.add_argument("--model", default=DEFAULT_MODEL)
        sub.add_argument("--context", type=int, default=8192)
        sub.add_argument("--quota", type=int, help="GPU history tokens per layer (default 2048, adaptive or verify 8192)")
        add_block_arguments(sub)
        add_model_arguments(sub)
        sub.add_argument("--verify", action="store_true",
                         help="check every token against the full history on SSD (default quota 8192)")
        sub.add_argument("--max-new-tokens", type=int, default=64)
        sub.add_argument("--prefetch", action="store_true", help="try experimental adaptive prefetch")
        if name == "generate":
            sub.add_argument("--prompt", help="question or instruction")
            sub.add_argument("--file", type=Path, help="document to include in the prompt")
    try:
        if argv[:1] == ["benchmark"]:
            from pocketkv.store.bench import main as benchmark
            return benchmark(argv[1:])
        args = parser.parse_args(argv)
        if args.command == "doctor":
            from pocketkv.runtime import doctor
            return 0 if doctor(args.cache_dir.expanduser(), args.backend) else 1
        if args.max_new_tokens < 1 or args.max_new_tokens >= args.context:
            parser.error("generation length must be positive and below --context")
        if args.command == "generate":
            if not args.prompt and not args.file:
                parser.error("supply --prompt or --file")
            prompt = args.prompt or "Summarize this document."
            if args.file:
                prompt += "\n\n" + args.file.expanduser().read_text(encoding="utf-8")
        from pocketkv import PocketKV
        with PocketKV(args.model, max_context=args.context, cache_tokens=args.quota,
                      adaptive_blocks=args.adaptive_blocks, top_k=args.top_k, coverage=args.coverage, verify=args.verify,
                      backend=args.backend, cache_dir=args.cache_dir, prefetch=args.prefetch,
                      load_in_4bit=args.load_in_4bit) as model:
            if args.command == "generate":
                print(model.generate(prompt, args.max_new_tokens))
                return
            history = []
            print("Use /reset to clear the conversation or /exit to quit.")
            while True:
                line = input("You > ").strip()
                if line == "/exit":
                    break
                if line == "/reset":
                    history.clear()
                    continue
                if not line:
                    continue
                history.append({"role": "user", "content": line})
                try:
                    answer = model.generate_messages(history, args.max_new_tokens)
                except ValueError as exc:
                    history.pop()
                    print(f"{exc}. Try /reset.")
                    continue
                history.append({"role": "assistant", "content": answer})
                print(f"PocketKV > {answer}")
    except (EOFError, KeyboardInterrupt):
        return 130
    except (OSError, RuntimeError, ValueError, ImportError) as exc:
        hint = "Reduce --context or close other GPU applications." if "out of memory" in str(exc).lower() else "Run pocketkv doctor for local diagnostics."
        parser.exit(1, f"PocketKV error: {exc}\n{hint}\n")
