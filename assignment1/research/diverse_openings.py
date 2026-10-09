"""Two follow-up checks the review asked for.

1. Diverse-opening self-play: preset random two-move openings so the games are
   not one repeated trajectory. Reports the number of distinct move sequences.
2. A stronger-than-random opponent at a realistic budget: the official AI
   against the greedy defensive baseline and against MCTS, paired by opening
   and by colour.

Uses benchmark.run_game unchanged. Writes one JSON plus a short CSV/run log.
"""

import argparse
import csv
import hashlib
import json
import platform
import random
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path

import arena
import benchmark
from gomoku_ai import GomokuAI
from mcts_ai import GomokuAI as MCTSAI
from defensive_ai import GomokuAI as DefensiveAI

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT = Path(__file__).resolve().parent / "release_results" / "diverse_openings.json"


def random_opening(n, k, rng, plies=2):
    """Two random legal plies, spanning the board, never already won."""
    board = [[0] * n for _ in range(n)]
    moves = []
    for index in range(plies):
        color = 1 + index % 2
        free = [(r, c) for r in range(n) for c in range(n) if board[r][c] == 0]
        rng.shuffle(free)
        for row, col in free:
            board[row][col] = color
            if not arena.check_win(board, row, col, color, k):
                moves.append((row, col))
                break
            board[row][col] = 0
    return tuple(moves)


def distinct_sequences(records):
    return len({tuple(tuple(m["move"]) for m in g["moves"]) for g in records})


def summarize_group(records):
    wins = sum(g["outcome_a"] == "win" for g in records)
    draws = sum(g["outcome_a"] == "draw" for g in records)
    turns = [m for g in records for m in g["moves"] if m["player"] == g["a_color"]]
    times = [m["elapsed_s"] for m in turns]
    depths = [m["search"]["depth"] for m in turns if "search" in m]
    searched = [d for d in depths if d > 0]
    return {
        "games": len(records), "wins": wins, "draws": draws,
        "losses": len(records) - wins - draws,
        "mean_moves": statistics.mean(len(g["moves"]) + len(g["opening"]) for g in records),
        "distinct_sequences": distinct_sequences(records),
        "mean_step_s": statistics.mean(times) if times else 0.0,
        "max_step_s": max(times) if times else 0.0,
        "searched_plies": len(searched),
        "mean_searched_depth": statistics.mean(searched) if searched else 0.0,
        "max_searched_depth": max(searched) if searched else 0,
        "protocol_failures": sum(bool(m["error"]) for g in records for m in g["moves"]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--time", type=float, default=1.0)
    parser.add_argument("--games", type=int, default=16,
                        help="games per configuration for diverse-opening self-play")
    parser.add_argument("--opp-games", type=int, default=10,
                        help="games per opponent at (15,5)")
    parser.add_argument("--opp-time", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=20261009)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    metadata = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version, "platform": platform.platform(),
        "seed": args.seed, "command": sys.argv,
        "self_time_s": args.time, "opponent_time_s": args.opp_time,
        "self_games_per_config": args.games, "opponent_games_per_config": args.opp_games,
        "file_sha256": {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                        for name in ("gomoku_ai.py", "arena.py", "random_ai.py",
                                     "benchmark.py", "mcts_ai.py")},
        "notes": "Preset two random plies per game; openings are logged per record. "
                 "Wall-clock budgets make the searched plies vary between runs.",
    }

    records = {"self": [], "defensive": [], "mcts": []}
    groups = {"self": [], "defensive": [], "mcts": []}

    for n, k in ((9, 4), (15, 5), (15, 7)):
        for index in range(args.games):
            rng = random.Random(args.seed + n * 100000 + k * 1000 + index)
            opening = random_opening(n, k, rng)
            record = benchmark.run_game(n, k, args.time, "self", 6, index,
                                        args.seed + n * 1000 + index, opening=opening)
            records["self"].append(record)
            groups["self"].append({"N": n, "K": k, "index": index,
                                   "outcome": record["outcome_a"],
                                   "plies": len(record["moves"]) + len(opening),
                                   "opening": [list(m) for m in opening]})
        print(f"self ({n},{k}) done: {distinct_sequences(records['self'])} sequences", flush=True)

    for label, opponent in (("defensive", DefensiveAI), ("mcts", MCTSAI)):
        for index in range(args.opp_games):
            rng = random.Random(args.seed + 700000 + index)
            opening = random_opening(15, 5, rng)
            record = benchmark.run_game(15, 5, args.opp_time, "challenge", 6, index,
                                        args.seed + 800000 + index,
                                        opponent_class=opponent, opening=opening)
            records[label].append(record)
        groups[label] = [{"N": 15, "K": 5, "index": i,
                          "outcome": r["outcome_a"],
                          "plies": len(r["moves"]) + len(r["opening"]),
                          "opening": [list(m) for m in r["opening"]]}
                         for i, r in enumerate(records[label])]
        print(f"{label} done", flush=True)

    summary = {}
    for label in ("self", "defensive", "mcts"):
        if label == "self":
            for n, k in ((9, 4), (15, 5), (15, 7)):
                subset = [g for g in records["self"] if g["board"] == n and g["win"] == k]
                summary[f"self_{n}_{k}"] = summarize_group(subset)
        else:
            summary[label] = summarize_group(records[label])

    payload = {"metadata": metadata, "summary": summary,
               "games": {label: records[label] for label in records},
               "groups": groups}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8")
    with args.output.with_suffix(".csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["group", "games", "wins", "draws", "losses", "mean_moves",
                         "distinct_sequences", "mean_step_s", "max_step_s",
                         "searched_plies", "mean_searched_depth", "max_searched_depth",
                         "protocol_failures"])
        for name, row in summary.items():
            writer.writerow([name] + [row[key] for key in
                                      ("games", "wins", "draws", "losses", "mean_moves",
                                       "distinct_sequences", "mean_step_s", "max_step_s",
                                       "searched_plies", "mean_searched_depth",
                                       "max_searched_depth", "protocol_failures")])
    for name, row in summary.items():
        print(name, json.dumps(row, ensure_ascii=False))


if __name__ == "__main__":
    main()
