"""Second fork pilot: role/color-balanced trajectories and same-root profiling."""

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

import arena
from benchmark import run_game
from benchmark_pvs import state_signature
from gomoku_ai import _Position, _SearchTimeout
from research.balanced_positions import POLICY, ROLES, canonical_key, make_cases
from research.fork_split import VARIANTS
from research.study_forks import ASSIGNMENT, ROOT, digest, old_roots, write_json

SOURCES = (
    "arena.py", "benchmark.py", "benchmark_pvs.py", "gomoku_ai.py", "gomoku_game.py",
    "research/fork_split.py", "research/study_forks.py",
    "research/balanced_positions.py", "research/study_balanced_forks.py",
    "research/verify_balanced_forks.py", "research/test_balanced_forks.py",
)
PREVIOUS_EVIDENCE = ("research/results/plan.json", "research/results/fixed_depth.json",
                     "research/results/matches.json")


def previous_roots():
    excluded = set()
    for n, k, flat in old_roots():
        board = [list(flat[r * n:(r + 1) * n]) for r in range(n)]
        excluded.add(canonical_key(n, k, board))
    pilot = json.loads((ROOT / "results" / "plan.json").read_text(encoding="utf-8"))
    for case in pilot["cases"]:
        excluded.add(canonical_key(case["N"], case["K"], case["board"]))
    return excluded


def profile_root(case, cls, budgets):
    """Separate initial ordering, first depth-1 iteration, and public whole call."""
    ai = cls(case["player"], case["N"], case["K"])
    _, cells, _, fallback = ai._prepare(case["board"], 5.0)
    position = _Position(ai, cells)
    before = state_signature(position)
    started = time.perf_counter()
    ai._deadline = started + 5.0
    candidates = None
    ordered_elapsed = None
    completed = False
    score = move = None
    try:
        candidates = ai._ordered_moves(position, ai.player_id, 0)
        ordered_elapsed = time.perf_counter() - started
        score, move = ai._search_root(position, 1, candidates[0] if candidates else fallback)
        completed = True
    except _SearchTimeout:
        pass
    first_elapsed = time.perf_counter() - started
    if state_signature(position) != before:
        raise AssertionError("same-root profile did not restore incremental state")
    calls = []
    for budget in budgets:
        agent = cls(case["player"], case["N"], case["K"])
        board = [row[:] for row in case["board"]]
        last = tuple(case["opening"][-1])
        move_public, elapsed, error = arena.call_get_move(agent, board, last, budget)
        failure = error or arena.validate_move(move_public, case["board"])
        if not failure and (type(move_public) is not tuple or
                            any(type(v) is not int for v in move_public)):
            failure = "not an (int, int) tuple"
        if not failure and elapsed > budget:
            failure = "wall-clock timeout"
        if board != case["board"]:
            failure = "input board changed"
        calls.append({"budget_s": budget, "move": move_public, "elapsed_s": elapsed,
                      "error": failure, "search": dict(agent.stats)})
        if failure:
            break
    return {"root_candidates": len(candidates) if candidates is not None else None,
            "initial_order_s": ordered_elapsed, "first_iteration_s": first_elapsed,
            "completed": completed, "score": score, "move": move,
            "nodes": ai.stats["nodes"], "q_nodes": ai.stats["q_nodes"],
            "state_restored": True, "calls": calls}


def summarize_profiles(plan, records):
    cases = {c["id"]: c for c in plan["cases"]}
    output = []
    for n, k in plan["configs"]:
        for role in ROLES:
            for variant in VARIANTS:
                rows = [r for r in records if r["variant"] == variant and
                        (cases[r["case"]]["N"], cases[r["case"]]["K"],
                         cases[r["case"]]["family"]) == (n, k, role)]
                by_case = defaultdict(list)
                for row in rows:
                    by_case[row["case"]].append(row)
                summary = {"N": n, "K": k, "family": role, "variant": variant,
                           "cases": len(by_case), "measurements": len(rows),
                           "completed": sum(r["completed"] for r in rows)}
                for field in ("initial_order_s", "first_iteration_s", "root_candidates",
                              "nodes", "q_nodes"):
                    values = [statistics.median(r[field] for r in rs
                                                if r["completed"] and r[field] is not None)
                              for rs in by_case.values()
                              if any(r["completed"] and r[field] is not None for r in rs)]
                    summary["mean_case_median_" + field] = statistics.mean(values) if values else None
                summary["budget_calls"] = []
                for budget in plan["times"]:
                    calls = [call for row in rows for call in row["calls"]
                             if call["budget_s"] == budget]
                    summary["budget_calls"].append({
                        "budget_s": budget, "calls": len(calls),
                        "mean_step_ms": statistics.mean(c["elapsed_s"] for c in calls) * 1000,
                        "mean_completed_depth": statistics.mean(c["search"]["depth"] for c in calls),
                        "first_depth_completed": sum(c["search"]["depth"] >= 1 for c in calls),
                        "protocol_failures": sum(bool(c["error"]) for c in calls),
                    })
                output.append(summary)
    return output


def summarize_games(plan, games):
    """Keep role/color weights fixed in bootstrap; the unit is a color pair."""
    cases = {c["id"]: c for c in plan["cases"]}
    groups = defaultdict(list)
    for game in games:
        case = cases[game["case"]]
        key = game["board"], game["win"], game["time_limit_s"], game["variant_a"], game["variant_b"]
        for role, player in ((case["family"], case["player"]), (case["family"], 0), ("all_roles", 0)):
            groups[(*key, role, player)].append(game)
    output = []
    for key, group in sorted(groups.items()):
        n, k, budget, a, b, role, player = key
        pairs = defaultdict(list)
        for game in group:
            pairs[game["case"]].append({"win": 1., "draw": .5, "loss": 0.}[game["outcome_a"]])
        if any(len(pair) != 2 for pair in pairs.values()):
            raise ValueError("complete color pair required")
        strata = defaultdict(list)
        for case_id, points in pairs.items():
            case = cases[case_id]
            strata[case["family"], case["player"]].append(statistics.mean(points))
        rng = random.Random(plan["seed"])
        values_by_stratum = [values for _, values in sorted(strata.items())]
        if all(len(set(values)) == 1 for values in values_by_stratum):
            point = sum(values[0] for values in values_by_stratum) / len(values_by_stratum)
            interval = [point, point]  # Every possible resample is identical.
        else:
            samples = sorted(
                sum(sum(rng.choices(values, k=len(values))) / len(values)
                    for values in values_by_stratum) / len(values_by_stratum)
                for _ in range(5000)
            )
            interval = [samples[125], samples[4874]]
        pair_values = [statistics.mean(pair) for pair in pairs.values()]
        output.append({
            "N": n, "K": k, "budget_s": budget, "variant_a": a, "variant_b": b,
            "family": role, "preset_player": player, "games": len(group),
            "opening_pairs": len(pairs), "wins": sum(g["outcome_a"] == "win" for g in group),
            "draws": sum(g["outcome_a"] == "draw" for g in group),
            "losses": sum(g["outcome_a"] == "loss" for g in group),
            "score_rate": statistics.mean(pair_values),
            "stratified_paired_bootstrap_95": interval,
            "informative_pairs": sum(value != .5 for value in pair_values),
            "on_move_wins": sum(g["winner"] == cases[g["case"]]["player"] for g in group),
        })
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-color", type=int, default=4)
    parser.add_argument("--seed", type=int, default=202609301)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results_balanced")
    args = parser.parse_args(argv)
    if not 1 <= args.per_color <= 20:
        parser.error("--per-color must be between 1 and 20")
    out = args.output_dir
    if any((out / name).exists() for name in ("plan.json", "profiles.json", "matches.json")):
        parser.error("existing evidence; choose a new output directory")
    excluded = previous_roots()
    cases, attempts = make_cases(args.seed, args.per_color, excluded=excluded)
    plan = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version, "platform": platform.platform(), "seed": args.seed,
        "configs": [(9, 4), (15, 5)], "roles": ROLES, "per_color": args.per_color,
        "policy": POLICY, "trajectory_attempts": attempts, "cases": cases,
        "times": [.1, .3], "repeats": 3, "root_depth": 1, "root_timeout_s": 5.,
        "variant_pairs": list(itertools.combinations(VARIANTS, 2)),
        "variants": {name: {"attack": cls(1, 5, 3).use_fork_attack,
                           "prevention": cls(1, 5, 3).use_fork_prevention}
                     for name, cls in VARIANTS.items()},
        "file_sha256": {p: hashlib.sha256((ASSIGNMENT / p).read_bytes()).hexdigest() for p in SOURCES},
        "previous_file_sha256": {
            p: hashlib.sha256((ASSIGNMENT / p).read_bytes()).hexdigest() for p in PREVIOUS_EVIDENCE},
        "exclusion_sha256": digest(sorted(excluded)),
        "notes": "Extended pilot, not powered confirmation. Four presets per role/color cell "
                 "double the per-role sample versus pilot 1, subject to a practical run budget. "
                 "One preset per independently seeded one-ply trajectory. No outcome selection. "
                 "Deduplicate all eight board symmetries and exclude v1/pilot roots. "
                 "Own-only and both may be tactical ceiling controls, not informative strength tests. "
                 "Profile identical roots before paired games; construction/init excluded from "
                 "ordering and depth-1 timing, included in public call timing except AI construction. "
                 "Shuffle variant profiles, budget call order, game blocks and color-leg order. "
                 "95% bootstrap fixes role/color weights and resamples complete preset color pairs. "
                 "Separate budgets/configurations; no pooling with previous study.",
    }
    plan["expected_profiles"] = len(cases) * len(VARIANTS) * plan["repeats"]
    plan["expected_budget_calls"] = plan["expected_profiles"] * len(plan["times"])
    plan["expected_games"] = len(cases) * len(plan["variant_pairs"]) * 2 * len(plan["times"])
    write_json(out / "plan.json", plan)
    plan_hash = digest(plan)
    print(f"Saved plan: {len(cases)} presets, {plan['expected_profiles']} profiles, "
          f"{plan['expected_games']} games; trajectories {attempts}", flush=True)
    rng = random.Random(args.seed)
    records = []
    for case in cases:
        for repeat in range(plan["repeats"]):
            order = list(VARIANTS)
            rng.shuffle(order)
            for index, variant in enumerate(order):
                budgets = list(plan["times"])
                rng.shuffle(budgets)
                row = {"case": case["id"], "variant": variant, "repeat": repeat, "order": index,
                       **profile_root(case, VARIANTS[variant], budgets)}
                records.append(row)
                if any(call["error"] for call in row["calls"]):
                    write_json(out / "profiles.json",
                               {"plan_sha256": plan_hash, "complete": False, "records": records})
                    raise RuntimeError("profile protocol failure saved; study stopped")
        write_json(out / "profiles.json",
                   {"plan_sha256": plan_hash, "complete": False, "records": records})
        print(f"Profiles {len(records)}/{plan['expected_profiles']}: {case['id']}", flush=True)
    write_json(out / "profiles.json", {"plan_sha256": plan_hash, "complete": True,
                                     "records": records, "summary": summarize_profiles(plan, records)})
    blocks = [(case, budget, a, b) for case in cases for budget in plan["times"]
              for a, b in plan["variant_pairs"]]
    rng.shuffle(blocks)
    games = []
    for case, budget, a, b in blocks:
        legs = [0, 1]
        rng.shuffle(legs)
        for leg in legs:
            game = run_game(case["N"], case["K"], budget, f"{a}_vs_{b}", 6, leg, case["seed"],
                            ai_class=VARIANTS[a], opponent_class=VARIANTS[b], opening=case["opening"])
            game.update(case=case["id"], family=case["family"], preset_player=case["player"],
                        variant_a=a, variant_b=b)
            games.append(game)
            if any(move["error"] for move in game["moves"]):
                write_json(out / "matches.json",
                           {"plan_sha256": plan_hash, "complete": False, "games": games})
                raise RuntimeError("game protocol failure saved; study stopped")
        if len(games) % 32 == 0:
            write_json(out / "matches.json",
                       {"plan_sha256": plan_hash, "complete": False, "games": games})
            print(f"Games {len(games)}/{plan['expected_games']}", flush=True)
    write_json(out / "matches.json", {"plan_sha256": plan_hash, "complete": True,
                                    "games": games, "summary": summarize_games(plan, games)})
    print(f"Saved complete balanced study to {out.resolve()}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
