"""Independent replay and completeness checks for the split-fork pilot."""

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from gomoku_game import GomokuGame
from research.fork_split import VARIANTS
from research.study_forks import (
    ASSIGNMENT, FAMILIES, board_key, classify, digest, old_roots,
    summarize_fixed, summarize_games, write_json,
)


def verify(plan, fixed, matches, check_sources=True):
    if fixed["plan_sha256"] != digest(plan) or matches["plan_sha256"] != digest(plan):
        raise ValueError("plan hash mismatch")
    previous = old_roots() if check_sources else set()
    if check_sources:
        for name, expected in plan["file_sha256"].items():
            if hashlib.sha256((ASSIGNMENT / name).read_bytes()).hexdigest() != expected:
                raise ValueError(f"source hash mismatch: {name}")
        if plan["exclusion_sha256"] != digest(sorted(previous)):
            raise ValueError("old root set changed")
    cases = {}
    boards = set()
    counts = Counter()
    for case in plan["cases"]:
        if case["id"] in cases:
            raise ValueError("duplicate case")
        game = GomokuGame(case["N"], case["K"])
        for move in case["opening"]:
            game.play(tuple(move))
        key = board_key(case["N"], case["K"], game.board)
        if game.finished or key in boards or game.board != case["board"] or (
            game.current_player != case["player"]
        ):
            raise ValueError("invalid/duplicate preset")
        if key in previous:
            raise ValueError("preset overlaps previous study roots")
        tactics = classify(game)
        if tactics != case["tactics"] or any(tactics["immediate"]):
            raise ValueError("preset tactical classification mismatch")
        if (case["family"] == "quiet_spread" and any(tactics["forks"])) or (
            case["family"] == "prospective_fork" and not any(tactics["forks"])
        ):
            raise ValueError("preset does not match its family")
        cases[case["id"]] = case
        boards.add(key)
        counts[case["N"], case["K"], case["family"]] += 1
    expected_counts = {(n, k, family): plan["cases_per_family"]
                       for n, k in plan["configs"] for family in FAMILIES}
    if dict(counts) != expected_counts:
        raise ValueError("missing preset strata")
    expected_fixed = {(case, depth, repeat, variant) for case in cases
                      for depth in plan["depths"] for repeat in range(plan["repeats"])
                      for variant in VARIANTS}
    measured = set()
    orders = defaultdict(set)
    for row in fixed["records"]:
        key = row["case"], row["depth"], row["repeat"], row["variant"]
        if key not in expected_fixed or key in measured:
            raise ValueError("missing/duplicate fixed-depth measurement")
        measured.add(key)
        orders[key[:3]].add(row["order"])
        case = cases[row["case"]]
        if not math.isfinite(row["elapsed_s"]) or row["elapsed_s"] < 0:
            raise ValueError("invalid fixed-depth timing")
        if row["completed"]:
            cell = row["move"]
            if type(row["score"]) is not int or type(cell) is not int or (
                not 0 <= cell < case["N"] ** 2 or case["board"][cell // case["N"]][cell % case["N"]]
            ):
                raise ValueError("invalid fixed-depth result")
        elif row["score"] is not None or row["move"] is not None:
            raise ValueError("unfinished fixed-depth result was submitted")
    if measured != expected_fixed or any(order != {0, 1, 2, 3} for order in orders.values()):
        raise ValueError("incomplete fixed-depth block")
    if len(measured) != plan["expected_fixed_measurements"]:
        raise ValueError("incorrect planned measurement count")
    if fixed["summary"] != summarize_fixed(plan, fixed["records"]):
        raise ValueError("fixed-depth summary mismatch")
    expected_games = {(case, budget, a, b, color) for case in cases for budget in plan["times"]
                      for a, b in plan["variant_pairs"] for color in (1, 2)}
    played = set()
    timed_moves = 0
    for record in matches["games"]:
        key = (record["case"], record["time_limit_s"], record["variant_a"],
               record["variant_b"], record["a_color"])
        if key not in expected_games or key in played:
            raise ValueError("missing/duplicate paired game")
        played.add(key)
        case = cases[record["case"]]
        if (record["board"], record["win"], record["family"], record["seed"], record["opening"]) != (
            case["N"], case["K"], case["family"], case["seed"], case["opening"]
        ):
            raise ValueError("paired game changed its preset")
        if record["game"] != record["a_color"] or type(record["a_color"]) is not int:
            raise ValueError("A color/leg mismatch")
        for role, field in (("variant_a", "agent_a"), ("variant_b", "agent_b")):
            cls = VARIANTS[record[role]]
            if record[field] != f"{cls.__module__}.{cls.__name__}":
                raise ValueError("agent role mismatch")
        game = GomokuGame(case["N"], case["K"])
        for move in case["opening"]:
            game.play(tuple(move))
        for move in record["moves"]:
            if move["error"] is not None or not math.isfinite(move["elapsed_s"]) or (
                not 0 <= move["elapsed_s"] <= record["time_limit_s"]
            ):
                raise ValueError("recorded protocol failure")
            if move["player"] != game.current_player or move["ply"] != game.move_count + 1:
                raise ValueError("recorded turn mismatch")
            game.play(tuple(move["move"]))
            timed_moves += 1
        outcome = "draw" if game.winner == 0 else (
            "win" if game.winner == record["a_color"] else "loss"
        )
        reason = "board full" if game.winner == 0 else f"{case['K']}-in-a-row"
        if not game.finished or (game.winner, outcome, reason) != (
            record["winner"], record["outcome_a"], record["reason"]
        ):
            raise ValueError("outcome disagrees with replay")
    if not matches["complete"] or played != expected_games or len(played) != plan["expected_games"]:
        raise ValueError("study does not contain every preregistered game")
    if matches["summary"] != summarize_games(matches["games"], plan["seed"]):
        raise ValueError("paired-game summary/interval mismatch")
    return {"cases": len(cases), "fixed_depth_measurements": len(measured),
            "fixed_depth_completed": sum(row["completed"] for row in fixed["records"]),
            "replayed_games": len(played), "timed_moves": timed_moves,
            "protocol_failures": 0, "plan_hashes_match": True,
            "source_hashes_match": check_sources, "summaries_and_intervals_match": True}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path(__file__).resolve().parent / "results")
    args = parser.parse_args(argv)
    data = [json.loads((args.directory / name).read_text(encoding="utf-8"))
            for name in ("plan.json", "fixed_depth.json", "matches.json")]
    result = verify(*data)
    write_json(args.directory / "verification.json", result)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
