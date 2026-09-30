"""Isolate transposition caching at a completed fixed depth on quiet positions."""

import hashlib
import json
import random
import statistics
import time
from pathlib import Path

from gomoku_ai import GomokuAI, _Position, _SearchTimeout

ROOT = Path(__file__).resolve().parent


def main():
    rng = random.Random(20260928)
    cases, records = [], []
    for index in range(6):
        board = [[0] * 5 for _ in range(5)]
        for ply, cell in enumerate(rng.sample(range(25), 4)):
            board[cell // 5][cell % 5] = 1 + ply % 2
        cases.append(board)
        for enabled in (False, True):
            ai = GomokuAI(1, 5, 5)
            ai.use_transposition = enabled
            ai.use_threat_search = False
            started, cells, _, _ = ai._prepare(board, 5.0)
            position = _Position(ai, cells)
            complete, score, move = True, None, None
            try:
                preferred = ai._ordered_moves(position, 1, 0)[0]
                score, move = ai._search_root(position, 4, preferred)
            except _SearchTimeout:
                complete = False
            records.append({"case": index, "cache": enabled, "depth": 4, "completed": complete,
                            "score": score, "move": divmod(move, 5) if move is not None else None,
                            "elapsed_s": time.perf_counter() - started, "stats": dict(ai.stats)})
        pair = records[-2:]
        if all(row["completed"] for row in pair):
            assert pair[0]["score"] == pair[1]["score"], "cache changed the fixed-depth value"
    summary = []
    for enabled in (False, True):
        rows = [row for row in records if row["cache"] == enabled]
        summary.append({"cache": enabled, "positions": len(rows),
                        "completed": sum(row["completed"] for row in rows),
                        "mean_step_s": statistics.mean(row["elapsed_s"] for row in rows),
                        "mean_nodes": statistics.mean(row["stats"]["nodes"] for row in rows),
                        "mean_tt_hits": statistics.mean(row["stats"]["tt_hits"] for row in rows),
                        "mean_tt_cutoffs": statistics.mean(row["stats"]["tt_cutoffs"] for row in rows)})
    output = {"seed": 20260928, "N": 5, "K": 5, "depth": 4, "budget_s": 5.0,
              "notes": "Four random legal opening stones. Fixed depth 4; threat extension disabled in both variants "
                       "to isolate caching. Pattern scoring and candidate sets identical. Constructor time excluded.",
              "file_sha256": {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                              for name in ("gomoku_ai.py", "benchmark_cache.py")},
              "positions": cases, "records": records, "summary": summary}
    path = ROOT / "results" / "cache_fixed_depth.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for row in summary:
        print(row)
    return int(not all(row["completed"] for row in records))


if __name__ == "__main__":
    raise SystemExit(main())
