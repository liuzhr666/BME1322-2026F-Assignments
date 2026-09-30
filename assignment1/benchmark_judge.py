"""Record protocol checks with the unchanged course judge and fixed random seed."""

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SEED = 20260928
CASES = (
    ("gomoku_ai.py", "random_ai.py", 15, 5, 5.0),
    ("gomoku_ai.py", "random_ai.py", 9, 4, 0.05),
    ("gomoku_ai.py", "random_ai.py", 15, 15, 0.05),
    ("mcts_ai.py", "random_ai.py", 9, 4, 0.1),
    ("gomoku_ai.py", "defensive_ai.py", 15, 5, 0.1),
)
SOURCES = ("gomoku_ai.py", "mcts_ai.py", "defensive_ai.py", "arena.py",
           "random_ai.py", "benchmark_judge.py")


def main():
    hashes = {
        name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
        for name in SOURCES
    }
    records = []
    for first, second, n, k, budget in CASES:
        argv = ["arena.py", first, second, "--board", str(n), "--win", str(k),
                "--time", str(budget), "--games", "2", "--quiet"]
        code = ("import random, runpy, sys; random.seed(%d); "
                "sys.argv=%r; runpy.run_path('arena.py', run_name='__main__')"
                % (SEED, argv))
        environment = os.environ.copy()
        environment["PYTHONIOENCODING"] = "utf-8"
        started = time.perf_counter()
        result = subprocess.run(
            [sys.executable, "-c", code], cwd=ROOT, capture_output=True,
            text=True, encoding="utf-8", env=environment,
            timeout=max(30, n * n * budget * 2),
        )
        record = {
            "argv": argv, "random_seed": SEED, "returncode": result.returncode,
            "total_elapsed_s": time.perf_counter() - started,
            "stdout": result.stdout, "stderr": result.stderr,
            "file_sha256": hashes,
        }
        records.append(record)
        games = [line for line in result.stdout.splitlines()
                 if line.startswith("Game ")]
        if (result.returncode or result.stderr or len(games) != 2
                or any("-in-a-row]" not in line and "[board full]" not in line
                       for line in games)):
            raise RuntimeError(f"Judge check failed: {argv}")
        print(f"Passed {first} vs {second}: N={n}, K={k}, budget={budget}s",
              flush=True)
    (ROOT / "results" / "arena_checks.json").write_text(
        json.dumps(records, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print("All five official-judge checks completed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
