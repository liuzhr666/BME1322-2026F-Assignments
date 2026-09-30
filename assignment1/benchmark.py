"""Reproducible matches, using the unmodified course judge's AI watchdog.

Records every move, seed, wall-clock duration, and search statistics. Outputs
JSON plus a small CSV summary. No third-party packages are required.
"""

import argparse
import csv
import hashlib
import json
import math
import platform
import random
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path

import arena
from gomoku_ai import GomokuAI
from random_ai import GomokuAI as RandomAI

ROOT = Path(__file__).resolve().parent


def run_game(n, k, budget, kind, depth, game_index, seed, *, ai_class=GomokuAI,
             opponent_class=None, options=None, opening=()):
    random.seed(seed)
    a_color = 1 + game_index % 2
    ai_a = ai_class(a_color, n, k)
    ai_a.max_depth = depth
    for name, value in (options or {}).items():
        setattr(ai_a, name, value)
    cls_b = opponent_class or (GomokuAI if kind == "self" else RandomAI)
    ai_b = cls_b(3 - a_color, n, k)
    agents = {a_color: ai_a, 3 - a_color: ai_b}
    board = [[0] * n for _ in range(n)]
    last = {1: None, 2: None}
    for index, move in enumerate(opening):
        color = 1 + index % 2
        if arena.validate_move(move, board):
            raise ValueError("invalid preset opening")
        row, col = move
        board[row][col] = color
        last[color] = move
        if arena.check_win(board, row, col, color, k):
            raise ValueError("preset opening is already terminal")
    moves = []
    winner = 0
    reason = "board full"
    for ply in range(len(opening), n * n):
        color = 1 + ply % 2
        before = [row[:] for row in board]
        move, elapsed, error = arena.call_get_move(agents[color], board, last[3 - color], budget)
        failure = error or arena.validate_move(move, board)
        if not failure and (type(move) is not tuple or any(type(v) is not int for v in move)):
            failure = "not an (int, int) tuple"
        if not failure and elapsed > budget:
            failure = "wall-clock timeout"
        if board != before:
            failure = "judge board was modified"
        record = {"ply": ply + 1, "player": color, "move": move,
                  "elapsed_s": elapsed, "error": failure}
        stats = getattr(agents[color], "stats", None)
        if stats:
            record["search"] = dict(stats)
        moves.append(record)
        if failure:
            winner, reason = 3 - color, failure
            break
        row, col = move
        board[row][col] = color
        last[color] = move
        if arena.check_win(board, row, col, color, k):
            winner, reason = color, f"{k}-in-a-row"
            break
    return {"kind": kind, "board": n, "win": k, "depth": depth,
            "time_limit_s": budget, "game": game_index + 1, "seed": seed,
            "a_color": a_color, "winner": winner, "reason": reason,
            "agent_a": f"{ai_class.__module__}.{ai_class.__name__}",
            "agent_b": f"{cls_b.__module__}.{cls_b.__name__}",
            "options": options or {}, "opening": list(opening),
            "outcome_a": "draw" if winner == 0 else "win" if winner == a_color else "loss",
            "moves": moves}


def summarize(records):
    summaries = []
    keys = sorted({(g["kind"], g["board"], g["win"], g["depth"]) for g in records})
    for kind, n, k, depth in keys:
        group = [g for g in records if (g["kind"], g["board"], g["win"], g["depth"]) ==
                 (kind, n, k, depth)]
        for color in (0, 1, 2):
            games = [g for g in group if color == 0 or g["a_color"] == color]
            if not games:
                continue
            turns = [m for g in games for m in g["moves"] if m["player"] == g["a_color"]]
            times = [m["elapsed_s"] for m in turns]
            depths = [m["search"]["depth"] for m in turns if "search" in m]
            wins = sum(g["outcome_a"] == "win" for g in games)
            draws = sum(g["outcome_a"] == "draw" for g in games)
            summaries.append({
                "kind": kind, "N": n, "K": k, "max_depth": depth,
                "a_color": {0: "all", 1: "black", 2: "white"}[color], "games": len(games),
                "wins": wins, "draws": draws, "losses": len(games) - wins - draws,
                "win_rate": wins / len(games),
                "mean_moves": statistics.mean(len(g["moves"]) + len(g.get("opening", [])) for g in games),
                "mean_step_s": statistics.mean(times), "max_step_s": max(times),
                "mean_completed_depth": statistics.mean(depths),
                "mean_nodes": statistics.mean(m.get("search", {}).get("nodes", 0) for m in turns),
                "mean_q_nodes": statistics.mean(m.get("search", {}).get("q_nodes", 0) for m in turns),
                "mean_tt_hits": statistics.mean(m.get("search", {}).get("tt_hits", 0) for m in turns),
                "mean_simulations": statistics.mean(m.get("search", {}).get("simulations", 0) for m in turns),
                "protocol_failures": sum(bool(m["error"]) for g in games for m in g["moves"]),
            })
    return summaries


def save_results(path, metadata, records):
    summary = summarize(records)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"metadata": metadata, "summary": summary, "games": records},
                               ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if summary:
        with path.with_suffix(".csv").open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(summary[0]))
            writer.writeheader()
            writer.writerows(summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--time", type=float, default=0.1)
    parser.add_argument("--games", type=int, default=40, help="random games per configuration; alternate colors")
    parser.add_argument("--self-games", type=int, default=8)
    parser.add_argument("--configs", nargs="+", default=["5,3", "9,4", "15,5", "15,7"])
    parser.add_argument("--depths", nargs="*", type=int, default=[1, 2], help="ablation on 9,4 vs random")
    parser.add_argument("--seed", type=int, default=20260928)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "benchmark.json")
    args = parser.parse_args()
    if not math.isfinite(args.time) or args.time <= 0 or args.games < 2 or args.games % 2:
        parser.error("--time must be positive and finite; --games must be an even number >= 2")
    if args.self_games < 0 or args.self_games % 2 or any(d < 1 for d in args.depths):
        parser.error("--self-games must be even and >= 0; depths must be positive")
    try:
        configs = [tuple(map(int, value.split(","))) for value in args.configs]
        if any(len(config) != 2 or not 3 <= config[1] <= config[0] for config in configs):
            raise ValueError
    except ValueError:
        parser.error("each configuration must be N,K with 3 <= K <= N")
    metadata = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(), "python": sys.version,
        "platform": platform.platform(), "processor": platform.processor(), "seed": args.seed,
        "time_limit_s": args.time, "command": sys.argv,
        "file_sha256": {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                        for name in ("gomoku_ai.py", "arena.py", "random_ai.py", "benchmark.py")},
        "notes": "Empty starting boards; colors alternate. Self-play is deterministic for a fixed completed depth. "
                 "Wall-clock budgets can change search depth and therefore moves across runs.",
    }
    batches = [("random", n, k, 6, args.games) for n, k in configs]
    batches += [("self", n, k, 6, args.self_games) for n, k in configs if args.self_games]
    batches += [("depth", 9, 4, depth, args.games) for depth in args.depths]
    records = []
    for kind, n, k, depth, count in batches:
        print(f"Running {kind}: ({n}, {k}), depth {depth}, {count} games", flush=True)
        for index in range(count):
            # Same per-game seed across depths permits paired random baselines.
            seed = args.seed + n * 100000 + k * 1000 + index
            record = run_game(n, k, args.time, kind, depth, index, seed)
            records.append(record)
            if (index + 1) % 10 == 0 or index + 1 == count:
                print(f"  {index + 1}/{count} finished", flush=True)
        save_results(args.output, metadata, records)
        row = next(s for s in summarize(records) if
                   (s["kind"], s["N"], s["K"], s["max_depth"], s["a_color"]) ==
                   (kind, n, k, depth, "all"))
        print(f"  W/D/L {row['wins']}/{row['draws']}/{row['losses']}; "
              f"mean step {row['mean_step_s']:.5f}s; faults {row['protocol_failures']}", flush=True)
    print(f"Saved {len(records)} games to {args.output}")
    return int(any(m["error"] for g in records for m in g["moves"]))


if __name__ == "__main__":
    raise SystemExit(main())
