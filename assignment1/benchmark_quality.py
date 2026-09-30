"""Held-out paired matches and an equal-tree performance comparison.

The previous implementation is frozen in baselines/previous_ai.py. Timing
experiments run sequentially; do not run other benchmarks at the same time.
"""

import argparse
import hashlib
import json
import math
import platform
import random
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import arena
from baselines.previous_ai import GomokuAI as PreviousAI, _Position as PreviousPosition
from benchmark import run_game, save_results, summarize
from benchmark_optimizations import paired_opening
from defensive_ai import GomokuAI as DefensiveAI
from gomoku_ai import GomokuAI, _Position
from gomoku_game import GomokuGame

ROOT = Path(__file__).resolve().parent


def held_out_openings(n, k, seed, count):
    development = json.loads((ROOT / "baselines" / "development_openings.json").read_text(encoding="utf-8"))
    seen = {tuple(map(tuple, row["moves"])) for row in development["openings"]
            if (row["N"], row["K"]) == (n, k)}
    if count > 25 * 24 - len(seen):
        raise ValueError("Too many distinct two-stone openings requested for the 5x5 center region")
    result = []
    candidate_seed = seed + n * 100000 + k * 1000
    # Reject duplicate boards, not merely duplicate seeds. Decisions never
    # depend on match outcomes, and the same accepted pairs serve every budget.
    while len(result) < count:
        opening = paired_opening(n, candidate_seed)
        key = tuple(opening)
        if key not in seen:
            seen.add(key)
            result.append((candidate_seed, opening))
        candidate_seed += 1
    return result


def quiet_positions(seed, count):
    rng = random.Random(seed)
    cases = []
    for n, k, stones, depth in ((5, 5, 4, 4), (9, 5, 8, 3), (15, 5, 10, 3)):
        accepted = 0
        while accepted < count:
            game = GomokuGame(n, k)
            center = n // 2
            choices = [(r, c) for r in range(max(0, center - 3), min(n, center + 4))
                       for c in range(max(0, center - 3), min(n, center + 4))]
            for move in rng.sample(choices, stones):
                game.play(move)
                if game.finished:
                    break
            if game.finished:
                continue
            ai = GomokuAI(game.current_player, n, k)
            state = _Position(ai, [v for row in game.board for v in row])
            if state.threats[1] or state.threats[2]:
                continue
            cases.append({"N": n, "K": k, "depth": depth, "board": game.board,
                          "player": game.current_player})
            accepted += 1
    return cases


def fixed_tree_study(seed, count=6, repeats=5):
    cases = quiet_positions(seed, count)
    variants = {
        "previous": (PreviousAI, PreviousPosition, {}),
        "current": (GomokuAI, _Position, {}),
        "without_line_cache": (GomokuAI, _Position, {"use_line_cache": False}),
        "without_incremental_ordering": (GomokuAI, _Position, {"use_incremental_ordering": False}),
    }
    records = []
    rng = random.Random(seed)
    for index, case in enumerate(cases):
        expected_current = None
        for repeat in range(repeats):
            names = list(variants)
            rng.shuffle(names)  # Avoid always measuring one version on a colder CPU.
            for name in names:
                cls, position_cls, options = variants[name]
                ai = cls(case["player"], case["N"], case["K"])
                ai.use_threat_search = ai.use_fork_defense = False
                for key, value in options.items():
                    setattr(ai, key, value)
                start = time.perf_counter()
                _, cells, _, fallback = ai._prepare(case["board"], 30)
                state = position_cls(ai, cells)
                score, move = ai._search_root(state, case["depth"], fallback)
                elapsed = time.perf_counter() - start
                signature = (score, move, ai.stats["nodes"])
                if name != "previous":
                    if expected_current is None:
                        expected_current = signature
                    if signature != expected_current:
                        raise AssertionError(
                            f"Current variant tree mismatch on case {index}: "
                            f"{signature} != {expected_current}"
                        )
                records.append({"variant": name, "case": index, "repeat": repeat,
                                "elapsed_s": elapsed, "score": score, "move": move,
                                "nodes": ai.stats["nodes"]})
    summary = []
    for n in (5, 9, 15):
        for name in variants:
            medians = [statistics.median(r["elapsed_s"] for r in records
                                        if r["variant"] == name and r["case"] == index)
                       for index, case in enumerate(cases) if case["N"] == n]
            summary.append({"N": n, "variant": name, "positions": len(medians),
                            "mean_case_median_s": statistics.mean(medians)})
    return {"positions": cases, "repeats": repeats, "records": records, "summary": summary,
            "notes": "Full completed depth; threat extensions/fork filtering disabled in every variant. "
                     "Fresh agent/cache per measurement; initialization inside get_move is included. "
                     "Identical scores, selected moves and normal-node counts are asserted "
                     "only among current variants. Previous uses a different candidate width. "
                     "Median of five runs per case, then average across cases."}


def pair_intervals(games, seed):
    """Bootstrap color-swapped OPENING PAIRS, not correlated individual games."""
    rng = random.Random(seed)
    output = []
    keys = sorted({(g["kind"], g["board"], g["win"], g["time_limit_s"]) for g in games})
    points = {"win": 1.0, "draw": 0.5, "loss": 0.0}
    for kind, n, k, budget in keys:
        group = [g for g in games if (g["kind"], g["board"], g["win"], g["time_limit_s"]) ==
                 (kind, n, k, budget)]
        pairs = {}
        for game in group:
            pairs.setdefault(game["seed"], []).append(points[game["outcome_a"]])
        if any(len(pair) != 2 for pair in pairs.values()):
            raise ValueError("Each opening must have both color assignments")
        values = [statistics.mean(pair) for pair in pairs.values()]
        samples = sorted(statistics.mean(rng.choices(values, k=len(values))) for _ in range(5000))
        output.append({"kind": kind, "N": n, "K": k, "time_limit_s": budget,
                       "opening_pairs": len(values), "score_rate": statistics.mean(values),
                       "paired_bootstrap_95": [samples[125], samples[4874]]})
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--games", type=int, default=20)
    parser.add_argument("--times", type=float, nargs="+", default=[0.1, 0.3])
    parser.add_argument("--seed", type=int, default=20261011,
                        help="Separate from the original development openings (20260928)")
    parser.add_argument("--positions-only", action="store_true")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "quality.json")
    args = parser.parse_args()
    if args.games < 2 or args.games % 2 or any(not math.isfinite(t) or t <= 0 for t in args.times):
        parser.error("games must be positive and even; times must be positive and finite")
    names = ("gomoku_ai.py", "baselines/previous_ai.py", "baselines/development_openings.json", "defensive_ai.py", "arena.py",
             "benchmark.py", "benchmark_quality.py", "benchmark_optimizations.py")
    metadata = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(), "python": sys.version,
        "platform": platform.platform(), "seed": args.seed, "command": sys.argv,
        "file_sha256": {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in names},
        "notes": "A is the current AI. For each seed/opening and time limit, swap A/B colors. "
                 "Openings exclude development boards and exact duplicates, independent of outcomes. "
                 "All accepted presets, including losses/draws, are retained. Timing runs are sequential.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    print("Running equal-tree performance study", flush=True)
    performance = fixed_tree_study(args.seed)
    performance["metadata"] = metadata
    performance_path = args.output.with_name(args.output.stem + "_performance.json")
    performance_path.write_text(json.dumps(performance, indent=2) + "\n", encoding="utf-8")
    if args.positions_only:
        return 0
    records = []
    openings = {(n, k): held_out_openings(n, k, args.seed, args.games // 2)
                for n, k in ((9, 4), (15, 5))}
    for budget in args.times:
        for kind, opponent in (("current_vs_previous", PreviousAI), ("current_vs_defensive", DefensiveAI)):
            for n, k in ((9, 4), (15, 5)):
                # Include the budget in the group name: the generic CSV groups by kind/N/K/depth.
                label = f"{kind}_{budget:g}s"
                print(f"Running {label}: ({n}, {k}), {args.games} games", flush=True)
                for index in range(args.games):
                    seed, opening = openings[n, k][index // 2]
                    records.append(run_game(n, k, budget, label, 6, index, seed,
                                            opponent_class=opponent, opening=opening))
                    if (index + 1) % 10 == 0:
                        print(f"  {index + 1}/{args.games} finished", flush=True)
                save_results(args.output, metadata, records)
                row = next(r for r in summarize(records) if r["kind"] == label and r["N"] == n
                           and r["a_color"] == "all")
                print(f"  A W/D/L {row['wins']}/{row['draws']}/{row['losses']}; faults {row['protocol_failures']}", flush=True)
    intervals = {"metadata": metadata, "summary": pair_intervals(records, args.seed),
                 "notes": "Score = (wins + 0.5*draws)/games. Resample color-swapped opening pairs "
                          "5000 times; intervals describe this small opening sample, not all Gomoku positions."}
    args.output.with_name(args.output.stem + "_intervals.json").write_text(
        json.dumps(intervals, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {len(records)} paired games", flush=True)
    return int(any(move["error"] for game in records for move in game["moves"]))


if __name__ == "__main__":
    raise SystemExit(main())
