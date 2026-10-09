"""Preregistered 2x2 fork pilot: diverse roots, fixed depth and paired games."""

import argparse
import hashlib
import itertools
import json
import platform
import random
import statistics
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from benchmark import run_game
from benchmark_pvs import state_signature
from gomoku_ai import GomokuAI as SubmittedAI, _Position, _SearchTimeout
from gomoku_game import GomokuGame
from research.fork_split import VARIANTS

ROOT = Path(__file__).resolve().parent
ASSIGNMENT = ROOT.parent
FAMILIES = ("center_two", "quiet_spread", "prospective_fork")
SOURCE_FILES = (
    "gomoku_ai.py", "gomoku_game.py", "arena.py", "benchmark.py", "benchmark_pvs.py",
    "research/fork_split.py", "research/study_forks.py",
    "research/test_fork_split.py", "research/verify_forks.py",
)


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def digest(data):
    raw = json.dumps(data, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def board_key(n, k, board):
    return n, k, tuple(value for row in board for value in row)


def old_roots():
    seen = set()
    for name in ("benchmark", "optimizations", "quality", "advanced"):
        data = json.loads((ASSIGNMENT / "results" / f"{name}.json").read_text(encoding="utf-8"))
        for row in data["games"]:
            game = GomokuGame(row["board"], row["win"])
            for move in row.get("opening", []):
                game.play(tuple(move))
            seen.add(board_key(game.board_size, game.win_length, game.board))
    for name in ("pvs_exploration", "pvs_quiet", "quality_performance"):
        data = json.loads((ASSIGNMENT / "results" / f"{name}.json").read_text(encoding="utf-8"))
        for row in data["positions"]:
            seen.add(board_key(row["N"], row["K"], row["board"]))
    return seen


def classify(game):
    ai = SubmittedAI(game.current_player, game.board_size, game.win_length)
    state = _Position(ai, [v for row in game.board for v in row])
    return {
        "immediate": [len(state.threats[p]) for p in (1, 2)],
        "forks": [sum(targets.bit_count() >= 2
                      for targets in ai._forcing_targets(state, p).values()) for p in (1, 2)],
    }


def make_cases(seed, count, configs=((9, 4), (15, 5)), excluded=None):
    seen = set(excluded or ())
    cases = []
    for n, k in configs:
        for family_index, family in enumerate(FAMILIES):
            center = n // 2
            radius = 2 if family == "center_two" else 3
            choices = [(r, c) for r in range(max(0, center - radius), min(n, center + radius + 1))
                       for c in range(max(0, center - radius), min(n, center + radius + 1))]
            if family == "quiet_spread":
                choices = [(r, c) for r in range(n) for c in range(n)]
            accepted = attempts = 0
            while accepted < count:
                attempts += 1
                if attempts > 10000:
                    raise RuntimeError(f"Could not generate {family} ({n},{k})")
                candidate_seed = seed + n * 100000 + k * 1000 + family_index * 10000000 + attempts
                rng = random.Random(candidate_seed)
                stones = 2 if family == "center_two" else (
                    (12 if n == 9 else 14) if family == "quiet_spread" else (12 if n == 9 else 18)
                ) + accepted % 2
                opening = rng.sample(choices, stones)
                game = GomokuGame(n, k)
                for move in opening:
                    game.play(move)
                    if game.finished:
                        break
                if game.finished or board_key(n, k, game.board) in seen:
                    continue
                tactics = classify(game)
                if any(tactics["immediate"]):
                    continue
                has_fork = any(tactics["forks"])
                if (family == "quiet_spread" and has_fork) or (
                    family == "prospective_fork" and not has_fork
                ):
                    continue
                seen.add(board_key(n, k, game.board))
                cases.append({"id": f"{n}_{k}_{family}_{accepted}", "N": n, "K": k,
                              "family": family, "seed": candidate_seed, "opening": opening,
                              "board": game.board, "player": game.current_player,
                              "tactics": tactics})
                accepted += 1
    return cases


def fixed_depth(case, cls, depth):
    ai = cls(case["player"], case["N"], case["K"])
    _, cells, _, fallback = ai._prepare(case["board"], 5.0)
    position = _Position(ai, cells)
    before = state_signature(position)
    root_candidates = len(ai._ordered_moves(position, ai.player_id, 0))
    started = time.perf_counter()
    ai._deadline = started + 5.0
    score = move = None
    completed = True
    try:
        score, move = ai._search_root(position, depth, fallback)
    except _SearchTimeout:
        completed = False
    elapsed = time.perf_counter() - started
    if state_signature(position) != before:
        raise AssertionError("fixed-depth search did not restore its state")
    return {"elapsed_s": elapsed, "score": score, "move": move, "completed": completed,
            "root_candidates": root_candidates, "nodes": ai.stats["nodes"],
            "q_nodes": ai.stats["q_nodes"], "tt_hits": ai.stats["tt_hits"]}


def summarize_fixed(plan, records):
    output = []
    cases = {case["id"]: case for case in plan["cases"]}
    for n, k in plan["configs"]:
        for family in FAMILIES:
            for depth in plan["depths"]:
                for variant in VARIANTS:
                    rows = [r for r in records if r["depth"] == depth and r["variant"] == variant
                            and (cases[r["case"]]["N"], cases[r["case"]]["K"],
                                 cases[r["case"]]["family"]) == (n, k, family)]
                    medians = [statistics.median(r["elapsed_s"] for r in rows
                                                if r["case"] == case["id"] and r["completed"])
                               for case in plan["cases"] if (case["N"], case["K"], case["family"]) ==
                               (n, k, family) and any(r["case"] == case["id"] and r["completed"]
                                                     for r in rows)]
                    output.append({"N": n, "K": k, "family": family, "depth": depth,
                                   "variant": variant, "measurements": len(rows),
                                   "completed": sum(r["completed"] for r in rows),
                                   "mean_case_median_ms": statistics.mean(medians) * 1000 if medians else None,
                                   "mean_nodes": statistics.mean(r["nodes"] for r in rows),
                                   "mean_q_nodes": statistics.mean(r["q_nodes"] for r in rows),
                                   "mean_root_candidates": statistics.mean(r["root_candidates"] for r in rows)})
    return output


def summarize_games(games, seed):
    groups = defaultdict(list)
    for game in games:
        key = game["board"], game["win"], game["time_limit_s"], game["variant_a"], game["variant_b"]
        groups[(*key, game["family"])].append(game)
        groups[(*key, "all_families")].append(game)
    output = []
    for key, group in sorted(groups.items()):
        n, k, budget, a, b, family = key
        pairs = defaultdict(list)
        turns = []
        for game in group:
            points = {"win": 1.0, "draw": 0.5, "loss": 0.0}[game["outcome_a"]]
            pairs[game["case"]].append(points)
            turns.extend(move for move in game["moves"] if move["player"] == game["a_color"])
        if any(len(pair) != 2 for pair in pairs.values()):
            raise ValueError("Every opening requires both color assignments")
        values = [statistics.mean(pair) for pair in pairs.values()]
        rng = random.Random(seed)
        bootstrap = sorted(statistics.mean(rng.choices(values, k=len(values))) for _ in range(5000))
        output.append({"N": n, "K": k, "budget_s": budget, "family": family,
                       "variant_a": a, "variant_b": b, "games": len(group),
                       "opening_pairs": len(values),
                       "wins": sum(g["outcome_a"] == "win" for g in group),
                       "draws": sum(g["outcome_a"] == "draw" for g in group),
                       "losses": sum(g["outcome_a"] == "loss" for g in group),
                       "score_rate": statistics.mean(values),
                       "paired_bootstrap_95": [bootstrap[125], bootstrap[4874]],
                       "mean_step_ms": statistics.mean(m["elapsed_s"] for m in turns) * 1000,
                       "mean_completed_depth": statistics.mean(m["search"]["depth"] for m in turns),
                       "protocol_failures": sum(bool(m["error"]) for g in group for m in g["moves"])})
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=int, default=4, help="roots per family and configuration")
    parser.add_argument("--seed", type=int, default=20260930)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    args = parser.parse_args(argv)
    if not 2 <= args.cases <= 20:
        parser.error("--cases must be between 2 and 20")
    out = args.output_dir
    if any((out / name).exists() for name in ("plan.json", "fixed_depth.json", "matches.json")):
        parser.error("output exists; choose a new directory to preserve previous evidence")
    configs = ((9, 4), (15, 5))
    excluded = old_roots()
    cases = make_cases(args.seed, args.cases, configs, excluded)
    plan = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version, "platform": platform.platform(), "seed": args.seed,
        "configs": configs, "families": FAMILIES, "cases_per_family": args.cases,
        "times": [0.1, 0.3], "depths": [2, 3], "repeats": 3,
        "variant_pairs": list(itertools.combinations(VARIANTS, 2)), "cases": cases,
        "exclusion_sha256": digest(sorted(excluded)),
        "variants": {name: {"attack": cls(1, 5, 3).use_fork_attack,
                            "prevention": cls(1, 5, 3).use_fork_prevention}
                     for name, cls in VARIANTS.items()},
        "file_sha256": {name: hashlib.sha256((ASSIGNMENT / name).read_bytes()).hexdigest()
                        for name in SOURCE_FILES},
        "notes": "Pilot, not broad playing-strength proof. Root selection precedes outcomes. "
                 "Exclude previous experiment roots; deduplicate boards, not only seeds. "
                 "Four variants change only two fork switches, not immediate wins/blocks. "
                 "Every pair shares each preset with swapped AI colors and both budgets. "
                 "Timing is sequential; fixed-depth order and paired-game blocks are shuffled. "
                 "Paired intervals resample complete opening pairs, separately by configuration, "
                 "budget and family; all-families is an equally sampled mixture of three strata.",
    }
    plan["expected_games"] = len(cases) * len(plan["variant_pairs"]) * 2 * len(plan["times"])
    plan["expected_fixed_measurements"] = len(cases) * 4 * len(plan["depths"]) * plan["repeats"]
    write_json(out / "plan.json", plan)
    plan_hash = digest(plan)
    rng = random.Random(args.seed)
    measurements = []
    for case in cases:
        for depth in plan["depths"]:
            for repeat in range(plan["repeats"]):
                order = list(VARIANTS)
                rng.shuffle(order)
                for index, name in enumerate(order):
                    measurements.append({"case": case["id"], "depth": depth, "repeat": repeat,
                                         "order": index, "variant": name,
                                         **fixed_depth(case, VARIANTS[name], depth)})
        print(f"Fixed depth: {case['id']}", flush=True)
    write_json(out / "fixed_depth.json",
               {"plan_sha256": plan_hash, "records": measurements,
                "summary": summarize_fixed(plan, measurements)})
    records = []
    for n, k in configs:
        for budget in plan["times"]:
            for family in FAMILIES:
                group = [case for case in cases if (case["N"], case["K"], case["family"]) == (n, k, family)]
                blocks = [(case, a, b) for case in group for a, b in plan["variant_pairs"]]
                rng.shuffle(blocks)
                print(f"Matches ({n},{k}), {budget}s, {family}: {len(blocks)*2} games", flush=True)
                for case, a, b in blocks:
                    for leg in (0, 1):
                        game = run_game(n, k, budget, f"{a}_vs_{b}", 6, leg, case["seed"],
                                        ai_class=VARIANTS[a], opponent_class=VARIANTS[b],
                                        opening=case["opening"])
                        game.update(case=case["id"], family=family, variant_a=a, variant_b=b)
                        records.append(game)
                        if any(move["error"] for move in game["moves"]):
                            write_json(out / "matches.json", {"plan_sha256": plan_hash,
                                                             "complete": False, "games": records})
                            raise RuntimeError("Protocol failure recorded; study stopped without deleting it")
                    write_json(out / "matches.json", {"plan_sha256": plan_hash,
                                                     "complete": False, "games": records})
                print(f"  recorded {len(records)}/{plan['expected_games']}", flush=True)
    write_json(out / "matches.json", {"plan_sha256": plan_hash, "complete": True, "games": records,
                                     "summary": summarize_games(records, args.seed)})
    print(f"Saved {len(records)} games and {len(measurements)} measurements to {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
