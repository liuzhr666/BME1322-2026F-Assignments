"""Paired stronger-opponent matches and controlled search ablations."""

import argparse
import hashlib
import json
import platform
import random
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path

import arena
from benchmark import run_game, save_results, summarize
from defensive_ai import GomokuAI as DefensiveAI
from gomoku_ai import GomokuAI, MCTSAI, _Position
from gomoku_game import GomokuGame
from random_ai import GomokuAI as RandomAI

ROOT = Path(__file__).resolve().parent
VARIANTS = {
    "full": {},
    "without_tt": {"use_transposition": False},
    "without_threat_extension": {"use_threat_search": False},
    "window_evaluation_only": {"use_pattern_eval": False},
    "coordinate_order": {"use_move_ordering": False},
    "without_iterative_deepening": {"iterative_deepening": False},
}


def paired_opening(n, seed):
    rng = random.Random(seed)
    center = n // 2
    choices = [(r, c) for r in range(center - 2, center + 3) for c in range(center - 2, center + 3)]
    return rng.sample(choices, 2)


def positions(seed, count):
    rng = random.Random(seed)
    result = []
    while len(result) < count:
        game = GomokuGame(9, 4)
        cells = [(r, c) for r in range(2, 7) for c in range(2, 7)]
        rng.shuffle(cells)
        for move in cells[:rng.choice((6, 8, 10))]:
            game.play(move)
            if game.finished:
                break
        if game.finished:
            continue
        ai = GomokuAI(game.current_player, 9, 4)
        state = _Position(ai, [value for row in game.board for value in row])
        if state.threats[1] or state.threats[2]:
            continue
        result.append({"board": game.board, "player": game.current_player,
                       "last_move": game.last_moves[3 - game.current_player]})
    return result


def ablations(seed, budget, count):
    cases = positions(seed, count)
    records = []
    for name, options in VARIANTS.items():
        for index, case in enumerate(cases):
            ai = GomokuAI(case["player"], 9, 4)
            for key, value in options.items():
                setattr(ai, key, value)
            move, elapsed, error = arena.call_get_move(ai, case["board"], case["last_move"], budget)
            failure = error or arena.validate_move(move, case["board"])
            if not failure and elapsed > budget:
                failure = "wall-clock timeout"
            records.append({"variant": name, "case": index, "move": move,
                            "elapsed_s": elapsed, "error": failure, "stats": dict(ai.stats)})
    summary = []
    for name in VARIANTS:
        rows = [row for row in records if row["variant"] == name]
        summary.append({
            "variant": name, "positions": len(rows),
            "mean_step_s": statistics.mean(row["elapsed_s"] for row in rows),
            "mean_completed_depth": statistics.mean(row["stats"]["depth"] for row in rows),
            "completed_at_least_one_depth": sum(row["stats"]["depth"] > 0 for row in rows),
            "mean_nodes": statistics.mean(row["stats"]["nodes"] for row in rows),
            "mean_q_nodes": statistics.mean(row["stats"]["q_nodes"] for row in rows),
            "mean_tt_hits": statistics.mean(row["stats"]["tt_hits"] for row in rows),
            "protocol_failures": sum(bool(row["error"]) for row in rows),
        })
    return {"positions": cases, "variants": VARIANTS, "records": records, "summary": summary}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--games", type=int, default=20, help="even number per matchup/configuration")
    parser.add_argument("--time", type=float, default=0.1)
    parser.add_argument("--positions", type=int, default=12)
    parser.add_argument("--seed", type=int, default=20260928)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "optimizations.json")
    args = parser.parse_args()
    if args.games < 2 or args.games % 2 or args.positions < 1 or not 0 < args.time < float("inf"):
        parser.error("games must be positive and even; positions and finite time must be positive")
    metadata = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(), "python": sys.version,
        "platform": platform.platform(), "time_limit_s": args.time, "seed": args.seed,
        "command": sys.argv,
        "file_sha256": {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in
                        ("gomoku_ai.py", "defensive_ai.py", "random_ai.py", "arena.py",
                         "benchmark.py", "benchmark_optimizations.py")},
        "notes": "Every two games use the same legal two-stone opening and swap A/B colors. "
                 "Ablations share 12 positions by default and the same wall-clock budget; deeper is not automatically stronger.",
    }
    records = []
    matches = (("alphabeta_vs_defensive", GomokuAI, DefensiveAI, 6),
               ("mcts_vs_random", MCTSAI, RandomAI, 6),
               ("mcts_vs_alphabeta", MCTSAI, GomokuAI, 6),
               ("depth1_vs_depth6", GomokuAI, GomokuAI, 1))
    for kind, cls_a, cls_b, depth in matches:
        for n, k in ((9, 4), (15, 5)):
            print(f"Running {kind}: ({n}, {k}), {args.games} games", flush=True)
            for index in range(args.games):
                seed = args.seed + n * 100000 + k * 1000 + index // 2
                record = run_game(n, k, args.time, kind, depth, index, seed, ai_class=cls_a,
                                  opponent_class=cls_b, opening=paired_opening(n, seed))
                records.append(record)
                if (index + 1) % 10 == 0:
                    print(f"  {index + 1}/{args.games} finished", flush=True)
            save_results(args.output, metadata, records)
            row = next(s for s in summarize(records) if s["kind"] == kind and s["N"] == n and s["a_color"] == "all")
            print(f"  A W/D/L: {row['wins']}/{row['draws']}/{row['losses']}; faults {row['protocol_failures']}", flush=True)
    print("Running controlled optimization ablations", flush=True)
    study = ablations(args.seed, args.time, args.positions)
    study["metadata"] = metadata
    ablation_path = args.output.with_name(args.output.stem + "_ablations.json")
    ablation_path.write_text(json.dumps(study, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {len(records)} games and {len(study['records'])} position evaluations", flush=True)
    return int(any(m["error"] for g in records for m in g["moves"]) or
               any(row["error"] for row in study["records"]))


if __name__ == "__main__":
    raise SystemExit(main())
