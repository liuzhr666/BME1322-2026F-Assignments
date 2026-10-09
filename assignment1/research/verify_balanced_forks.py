"""Replay balanced fork evidence, independently enumerate tactics and provenance."""

import argparse
import hashlib
import itertools
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from gomoku_game import GomokuGame
from research.balanced_positions import (
    POLICY, ROLES, brute_tactics, canonical_key, make_cases, role_of, window_tactics,
)
from research.fork_split import VARIANTS
from research.study_balanced_forks import (
    PREVIOUS_EVIDENCE, SOURCES, previous_roots, summarize_games, summarize_profiles,
)
from research.study_forks import ASSIGNMENT, ROOT, digest, write_json


def finite_time(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def check_cell(cell, case):
    n = case["N"]
    return type(cell) is int and 0 <= cell < n * n and case["board"][cell // n][cell % n] == 0


def check_public_move(move, case):
    n = case["N"]
    return isinstance(move, (list, tuple)) and len(move) == 2 and all(
        type(v) is int and 0 <= v < n for v in move
    ) and case["board"][move[0]][move[1]] == 0


def verify(plan, profiles, matches, check_sources=True, enumerate_rules=True):
    if profiles["plan_sha256"] != digest(plan) or matches["plan_sha256"] != digest(plan):
        raise ValueError("plan hash mismatch")
    if plan["policy"] != POLICY or tuple(plan["roles"]) != ROLES or (
        plan["times"] != [.1, .3] or plan["root_depth"] != 1 or plan["root_timeout_s"] != 5.
    ):
        raise ValueError("declared design differs from implementation")
    if [tuple(pair) for pair in plan["variant_pairs"]] != list(itertools.combinations(VARIANTS, 2)):
        raise ValueError("variant pair grid changed")
    flags = {name: {"attack": cls(1, 5, 3).use_fork_attack,
                    "prevention": cls(1, 5, 3).use_fork_prevention}
             for name, cls in VARIANTS.items()}
    if plan["variants"] != flags:
        raise ValueError("variant flags changed")
    previous = previous_roots() if check_sources else set()
    if check_sources:
        for field, names in (("file_sha256", SOURCES), ("previous_file_sha256", PREVIOUS_EVIDENCE)):
            if set(plan[field]) != set(names):
                raise ValueError("source/evidence hash grid changed")
            for name, expected in plan[field].items():
                if hashlib.sha256((ASSIGNMENT / name).read_bytes()).hexdigest() != expected:
                    raise ValueError(f"source/evidence hash mismatch: {name}")
        if plan["exclusion_sha256"] != digest(sorted(previous)):
            raise ValueError("old input set changed")
    cases = {}
    seen = set()
    counts = Counter()
    trajectories = set()
    for case in plan["cases"]:
        if case["id"] in cases or (case["N"], case["K"], case["trajectory"]) in trajectories:
            raise ValueError("duplicate preset/trajectory")
        game = GomokuGame(case["N"], case["K"])
        for move in case["opening"]:
            game.play(tuple(move))
        key = canonical_key(case["N"], case["K"], game.board)
        if game.finished or key in seen or key in previous or game.board != case["board"] or (
            game.current_player != case["player"]
        ):
            raise ValueError("invalid, equivalent or previously used preset")
        tactics = window_tactics(case["board"], case["K"])
        if any(tactics["immediate"]) or tactics != case["tactics"] or (
            role_of(tactics, case["player"]) != case["family"]
        ):
            raise ValueError("tactical stratum mismatch")
        if enumerate_rules and brute_tactics(case["board"], case["K"]) != tactics:
            raise ValueError("independent placed-stone enumeration disagrees")
        seen.add(key)
        trajectories.add((case["N"], case["K"], case["trajectory"]))
        cases[case["id"]] = case
        counts[case["N"], case["K"], case["family"], case["player"]] += 1
    expected_counts = {(n, k, role, p): plan["per_color"] for n, k in plan["configs"]
                       for role in ROLES for p in (1, 2)}
    if dict(counts) != expected_counts:
        raise ValueError("role/color quotas changed")
    if check_sources:
        regenerated, attempts = make_cases(plan["seed"], plan["per_color"],
                                          plan["configs"], previous)
        if digest(regenerated) != digest(plan["cases"]) or attempts != plan["trajectory_attempts"]:
            raise ValueError("presets do not reproduce independent generator provenance")
    expected_profiles = {(c, v, repeat) for c in cases for v in VARIANTS
                         for repeat in range(plan["repeats"])}
    measured = set()
    orders = defaultdict(set)
    calls_total = 0
    for row in profiles["records"]:
        key = row["case"], row["variant"], row["repeat"]
        if key not in expected_profiles or key in measured:
            raise ValueError("missing/duplicate root profile")
        measured.add(key)
        orders[row["case"], row["repeat"]].add(row["order"])
        case = cases[row["case"]]
        if row["state_restored"] is not True or not finite_time(row["first_iteration_s"]):
            raise ValueError("profile state or timing failure")
        ordering = row["initial_order_s"]
        if ordering is not None and (not finite_time(ordering) or ordering > row["first_iteration_s"]):
            raise ValueError("invalid ordering timing")
        if row["completed"]:
            if type(row["score"]) is not int or not check_cell(row["move"], case) or ordering is None:
                raise ValueError("invalid completed root result")
        elif row["score"] is not None or row["move"] is not None:
            raise ValueError("incomplete root result was presented as complete")
        candidates = row["root_candidates"]
        if candidates is not None and (type(candidates) is not int or not 1 <= candidates <= case["N"]**2):
            raise ValueError("invalid root candidate count")
        for field in ("nodes", "q_nodes"):
            if type(row[field]) is not int or row[field] < 0:
                raise ValueError("invalid node count")
        budgets = set()
        for call in row["calls"]:
            budget = call["budget_s"]
            if budget not in plan["times"] or budget in budgets:
                raise ValueError("budget call grid changed")
            budgets.add(budget)
            if call["error"] is not None or not finite_time(call["elapsed_s"]) or (
                call["elapsed_s"] > budget or not check_public_move(call["move"], case)
            ):
                raise ValueError("recorded public call protocol failure")
            depth = call["search"]["depth"]
            if type(depth) is not int or not 0 <= depth <= 6:
                raise ValueError("invalid completed public depth")
            calls_total += 1
        if budgets != set(plan["times"]):
            raise ValueError("missing budget call")
    if not profiles["complete"] or measured != expected_profiles or (
        len(measured) != plan["expected_profiles"] or calls_total != plan["expected_budget_calls"]
    ) or any(order != {0, 1, 2, 3} for order in orders.values()):
        raise ValueError("incomplete root profile blocks")
    if profiles["summary"] != summarize_profiles(plan, profiles["records"]):
        raise ValueError("profile summary mismatch")
    expected_games = {(c, t, a, b, color) for c in cases for t in plan["times"]
                      for a, b in plan["variant_pairs"] for color in (1, 2)}
    played = set()
    moves_total = 0
    for record in matches["games"]:
        key = (record["case"], record["time_limit_s"], record["variant_a"],
               record["variant_b"], record["a_color"])
        if key not in expected_games or key in played:
            raise ValueError("missing/duplicate color game")
        played.add(key)
        case = cases[record["case"]]
        if (record["board"], record["win"], record["family"], record["preset_player"],
            record["seed"], digest(record["opening"])) != (
            case["N"], case["K"], case["family"], case["player"], case["seed"],
            digest(case["opening"])
        ) or record["game"] != record["a_color"] or type(record["a_color"]) is not int:
            raise ValueError("game changed preset or color assignment")
        for role, agent in (("variant_a", "agent_a"), ("variant_b", "agent_b")):
            cls = VARIANTS[record[role]]
            if record[agent] != f"{cls.__module__}.{cls.__name__}":
                raise ValueError("agent identity mismatch")
        game = GomokuGame(case["N"], case["K"])
        for move in case["opening"]:
            game.play(tuple(move))
        for move in record["moves"]:
            if move["error"] is not None or not finite_time(move["elapsed_s"]) or (
                move["elapsed_s"] > record["time_limit_s"]
            ):
                raise ValueError("recorded game protocol failure")
            if move["player"] != game.current_player or move["ply"] != game.move_count + 1:
                raise ValueError("turn/ply mismatch")
            game.play(tuple(move["move"]))
            moves_total += 1
        outcome = "draw" if game.winner == 0 else (
            "win" if game.winner == record["a_color"] else "loss"
        )
        reason = "board full" if game.winner == 0 else f"{case['K']}-in-a-row"
        if not game.finished or (game.winner, outcome, reason) != (
            record["winner"], record["outcome_a"], record["reason"]
        ):
            raise ValueError("winner/outcome disagrees with independent replay")
    if not matches["complete"] or played != expected_games or len(played) != plan["expected_games"]:
        raise ValueError("incomplete planned game grid")
    if matches["summary"] != summarize_games(plan, matches["games"]):
        raise ValueError("stratified paired summary/interval mismatch")
    return {
        "cases": len(cases), "role_color_cells": len(counts), "profiles": len(measured),
        "profiles_completed": sum(r["completed"] for r in profiles["records"]),
        "profile_budget_calls": calls_total, "replayed_games": len(played),
        "game_timed_moves": moves_total, "protocol_failures": 0,
        "placed_stone_tactics_match": enumerate_rules,
        "source_and_previous_evidence_hashes_match": check_sources,
        "generator_provenance_match": check_sources,
        "summaries_and_intervals_match": True,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=ROOT / "results_balanced")
    args = parser.parse_args(argv)
    data = [json.loads((args.directory / name).read_text(encoding="utf-8"))
            for name in ("plan.json", "profiles.json", "matches.json")]
    result = verify(*data)
    write_json(args.directory / "verification.json", result)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
