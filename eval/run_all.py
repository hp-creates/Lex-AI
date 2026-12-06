"""
Master evaluation runner for Lex-AI.

Usage:
    backend\\.venv\\Scripts\\python.exe -m eval.run_all --free-only --split test
    backend\\.venv\\Scripts\\python.exe -m eval.run_all --split test
"""

import argparse
import subprocess
import sys


def _run(mod: str, extra: list[str]) -> None:
    cmd = [sys.executable, "-m", mod, *extra]
    print(f"\n>>> Running: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["dev", "test", "all"], default="test")
    parser.add_argument("--free-only", action="store_true", help="Run only $0 local evaluations (golden_set + retrieval_eval)")
    args = parser.parse_args()

    _run("eval.golden_set", [])
    _run("eval.retrieval_eval", ["--split", args.split])

    if not args.free_only:
        _run("eval.chunking_eval", ["--split", args.split])
        _run("eval.latency_eval", ["--split", args.split, "--n", "55"])
        _run("eval.pipeline_eval", ["--split", args.split])


if __name__ == "__main__":
    main()
