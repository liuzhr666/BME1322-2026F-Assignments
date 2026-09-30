"""Diverse self-play and paired, single-switch comparisons of search features."""

import argparse
import hashlib
import json
import math
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

from benchmark import run_game, save_results, summarize
from benchmark_optimizations import paired_opening
from benchmark_quality import pair_intervals
from gomoku_ai import GomokuAI

ROOT = Path(__file__).resolve().parent
SELF_CONFIGS = ((5, 3), (9, 4), (15, 5), (15, 7))
MATCH_CONFIGS = ((9, 4), (15, 5))


class WindowOnlyAI(GomokuAI):
    def __init__(self, player_id, board_size, win_length):
        super().__init__(player_id, board_size, win_length)
        self.use_pattern_eval = False


class CoordinateOrderAI(GomokuAI):
    def __init__(self, player_id, board_size, win_length):
        super().__init__(player_id, board_size, win_length)
        self.use_move_ordering = False


class NoForkDefenseAI(GomokuAI):
    def __init__(self, player_id, board_size, win_length):
        super().__init__(player_id, board_size, win_length)
        self.use_fork_defense = False


VARIANTS = (
    ("window_only", WindowOnlyAI),
    ("coordinate_order", CoordinateOrderAI),
    ("no_fork_defense", NoForkDefenseAI),
)


def distinct_openings(n, k, seed, count, seen):
    """Return distinct two-stone boards, also excluding earlier study groups."""
    if count > 25 * 24 - len(seen):
        raise ValueError("not enough distinct two-stone openings")
    result = []
    candidate_seed = seed + n * 100000 + k * 1000
    while len(result) < count:
        opening = paired_opening(n, candidate_seed)
        key = tuple(opening)
        if key not in seen:
            seen.add(key)
            result.append((candidate_seed, opening))
        candidate_seed += 1
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-games", type=int, default=8)
    parser.add_argument("--games", type=int, default=20, help="even number per variant and configuration")
    parser.add_argument("--time", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=1322001)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "advanced.json")
    args = parser.parse_args()
    if args.self_games < 2 or args.self_games % 2 or args.games < 2 or args.games % 2:
        parser.error("--self-games and --games must be positive even numbers")
    if not math.isfinite(args.time) or args.time <= 0:
        parser.error("--time must be positive and finite")
    if args.self_games + args.games // 2 > 25 * 24:
        parser.error("too many distinct openings for the center 5x5 region")

    files = ("gomoku_ai.py", "arena.py", "benchmark.py",
             "benchmark_optimizations.py", "benchmark_quality.py", "benchmark_advanced.py")
    metadata = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version, "platform": platform.platform(),
        "command": sys.argv, "seed": args.seed, "time_limit_s": args.time,
        "file_sha256": {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in files},
        "notes": "Self-play uses a different two-stone board in every game, alternating A's color. "
                 "Each single-switch match uses the same opening twice, swapping A's color. "
                 "All variants share the same opening set within each N/K configuration.",
    }
    seen = {config: set() for config in SELF_CONFIGS}
    records = []
    for n, k in SELF_CONFIGS:
        openings = distinct_openings(n, k, args.seed, args.self_games, seen[n, k])
        print(f"Self-play ({n}, {k}): {len(openings)} distinct openings", flush=True)
        for index, (seed, opening) in enumerate(openings):
            records.append(run_game(n, k, args.time, "self_diverse", 6, index, seed,
                                    opponent_class=GomokuAI, opening=opening))
        save_results(args.output, metadata, records)
        row = next(r for r in summarize(records) if r["kind"] == "self_diverse"
                   and (r["N"], r["K"], r["a_color"]) == (n, k, "all"))
        print(f"  A W/D/L {row['wins']}/{row['draws']}/{row['losses']}; "
              f"faults {row['protocol_failures']}", flush=True)

    for n, k in MATCH_CONFIGS:
        openings = distinct_openings(n, k, args.seed + 10000000, args.games // 2, seen[n, k])
        for label, opponent in VARIANTS:
            kind = f"full_vs_{label}"
            print(f"{kind} ({n}, {k}): {args.games} paired games", flush=True)
            for index in range(args.games):
                seed, opening = openings[index // 2]
                records.append(run_game(n, k, args.time, kind, 6, index, seed,
                                        opponent_class=opponent, opening=opening))
            save_results(args.output, metadata, records)
            row = next(r for r in summarize(records) if r["kind"] == kind
                       and (r["N"], r["K"], r["a_color"]) == (n, k, "all"))
            print(f"  Full W/D/L {row['wins']}/{row['draws']}/{row['losses']}; "
                  f"faults {row['protocol_failures']}", flush=True)

    intervals = {"metadata": metadata,
                 "summary": pair_intervals([r for r in records if r["kind"] != "self_diverse"], args.seed)}
    args.output.with_name(args.output.stem + "_intervals.json").write_text(
        json.dumps(intervals, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {len(records)} games to {args.output}", flush=True)
    return int(any(move["error"] for game in records for move in game["moves"]))


if __name__ == "__main__":
    raise SystemExit(main())
