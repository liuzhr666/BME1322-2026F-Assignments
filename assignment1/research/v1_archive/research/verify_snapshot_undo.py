"""Verify immutable sources, full paired grids and independently reexecute trees."""

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from benchmark_pvs import state_signature
from gomoku_ai import GomokuAI, _Position
from gomoku_game import GomokuGame
from research.balanced_positions import ROLES, brute_tactics, canonical_key, role_of, window_tactics
from research.profile_extension import SOURCES as DIAGNOSTIC_SOURCES, summarize as summarize_diagnostic
from research.snapshot_undo import VARIANTS
from research.study_forks import ASSIGNMENT, ROOT, digest, write_json
from research.study_snapshot_undo import (
    EVIDENCE, SOURCES, fixed_search, input_cases, summarize_fixed, summarize_public, tree_signature,
)


def valid_time(value, positive=False):
    return type(value) in (int, float) and math.isfinite(value) and (
        value > 0 if positive else value >= 0
    )


def root_hash(case):
    ai = GomokuAI(case["player"], case["N"], case["K"])
    return digest(state_signature(_Position(ai, [v for row in case["board"] for v in row])))


def independent_tree(case, variant, depth):
    return fixed_search(case, VARIANTS[variant], depth)


def verify_diagnostic(directory):
    plan = json.loads((directory / "diagnostic_plan.json").read_text(encoding="utf-8"))
    data = json.loads((directory / "diagnostic.json").read_text(encoding="utf-8"))
    if data["plan_sha256"] != digest(plan) or set(plan["file_sha256"]) != set(DIAGNOSTIC_SOURCES):
        raise ValueError("diagnostic plan/source grid mismatch")
    for name, expected in plan["file_sha256"].items():
        if hashlib.sha256((ASSIGNMENT / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"diagnostic source mismatch: {name}")
    previous = ROOT / "results_balanced" / "plan.json"
    if hashlib.sha256(previous.read_bytes()).hexdigest() != plan["input_sha256"]:
        raise ValueError("diagnostic input source changed")
    cases = {c["id"]: c for c in plan["cases"]}
    seen = set()
    for row in data["records"]:
        if row["case"] not in cases or row["case"] in seen:
            raise ValueError("diagnostic input grid mismatch")
        seen.add(row["case"])
        if not valid_time(row["elapsed_s"]) or any(
            not valid_time(f["internal_s"]) or not valid_time(f["cumulative_s"])
            or f["calls"] < 0 for f in row["functions"]
        ):
            raise ValueError("invalid diagnostic timing")
    if seen != set(cases) or data["summary"] != summarize_diagnostic(data["records"]):
        raise ValueError("diagnostic summary/incompleteness")
    return sum(r["completed"] for r in data["records"])


def verify(plan, fixed, public, memory, check_sources=True, recheck_trees=True):
    for data in (fixed, public, memory):
        if data["plan_sha256"] != digest(plan):
            raise ValueError("optimization plan hash mismatch")
    if check_sources:
        for field, names in (("file_sha256", SOURCES), ("previous_file_sha256", EVIDENCE)):
            if set(plan[field]) != set(names):
                raise ValueError("source/evidence hash grid mismatch")
            for name, expected in plan[field].items():
                if hashlib.sha256((ASSIGNMENT / name).read_bytes()).hexdigest() != expected:
                    raise ValueError(f"source/evidence changed: {name}")
        expected, attempts, excluded_hash = input_cases(plan["seed"], plan["per_color"])
        if digest(expected) != digest(plan["cases"]) or (
            attempts != plan["validation_trajectory_attempts"] or excluded_hash != plan["exclusion_sha256"]
        ):
            raise ValueError("development/validation provenance mismatch")
    cases = {}
    canonical = set()
    counts = Counter()
    seeds = defaultdict(set)
    for case in plan["cases"]:
        game = GomokuGame(case["N"], case["K"])
        for move in case["opening"]:
            game.play(tuple(move))
        key = canonical_key(case["N"], case["K"], game.board)
        if case["id"] in cases or key in canonical or game.finished or game.board != case["board"] or (
            game.current_player != case["player"]
        ):
            raise ValueError("invalid/equivalent optimization input")
        tactics = window_tactics(game.board, case["K"])
        if any(tactics["immediate"]) or tactics != case["tactics"] or (
            role_of(tactics, case["player"]) != case["family"]
        ):
            raise ValueError("input tactical stratum mismatch")
        if check_sources and brute_tactics(game.board, case["K"]) != tactics:
            raise ValueError("independent tactical enumeration mismatch")
        cases[case["id"]] = case
        canonical.add(key)
        seeds[case["cohort"]].add(case["seed"])
        counts[case["cohort"], case["N"], case["K"], case["family"], case["player"]] += 1
    expected_counts = {(cohort, n, k, role, p): plan["per_color"]
                       for cohort in ("development", "validation")
                       for n, k in ((9, 4), (15, 5)) for role in ROLES for p in (1, 2)}
    if dict(counts) != expected_counts or seeds["development"] & seeds["validation"]:
        raise ValueError("cohort quotas or source seed independence mismatch")
    expected_grid = {(c, d, r, v) for c in cases for d in plan["depths"]
                     for r in range(plan["fixed_repeats"]) for v in VARIANTS}
    measured = set()
    pairs = defaultdict(dict)
    initial_hashes = {c: root_hash(case) for c, case in cases.items()}

    def check_result(row):
        case = cases[row["case"]]
        if not valid_time(row["elapsed_s"], positive=True) or (
            row["before_sha256"] != initial_hashes[row["case"]]
            or row["after_sha256"] != row["before_sha256"] or row["undo_stack_empty"] is not True
        ):
            raise ValueError("fixed state/timing failure")
        if row["completed"]:
            cell = row["move"]
            if type(row["score"]) is not int or type(cell) is not int or (
                not 0 <= cell < case["N"]**2 or case["board"][cell // case["N"]][cell % case["N"]]
            ):
                raise ValueError("invalid complete tree result")
        elif row["score"] is not None or row["move"] is not None:
            raise ValueError("partial tree result falsely completed")

    for row in fixed["records"]:
        key = row["case"], row["depth"], row["repeat"], row["variant"]
        if key not in expected_grid or key in measured:
            raise ValueError("missing/duplicate fixed measurement")
        measured.add(key)
        check_result(row)
        pairs[key[:3]][row["variant"]] = row
    if not fixed["complete"] or measured != expected_grid or len(measured) != plan["expected_fixed_records"]:
        raise ValueError("incomplete fixed-depth grid")
    for values in pairs.values():
        if {r["order"] for r in values.values()} != {0, 1}:
            raise ValueError("fixed pair order mismatch")
        if all(r["completed"] for r in values.values()) and (
            tree_signature(values["baseline"]) != tree_signature(values["snapshot"])
        ):
            raise ValueError("equal-tree signature mismatch")
    if fixed["summary"] != summarize_fixed(plan, fixed["records"]):
        raise ValueError("fixed paired time/interval summary mismatch")
    reexecuted = 0
    if recheck_trees:
        for case_id, case in cases.items():
            for depth in plan["depths"]:
                for variant in VARIANTS:
                    originals = [r for r in fixed["records"] if (r["case"], r["depth"], r["variant"]) ==
                                 (case_id, depth, variant) and r["completed"]]
                    if not originals:
                        continue
                    actual = independent_tree(case, variant, depth)
                    if not actual["completed"] or any(
                        tree_signature(row) != tree_signature(actual) for row in originals
                    ):
                        raise ValueError("independent tree reexecution disagrees")
                    reexecuted += 1
    expected_public = {(c, t, r, v) for c in cases for t in plan["times"]
                       for r in range(plan["public_repeats"]) for v in VARIANTS}
    called = set()
    orders = defaultdict(set)
    for row in public["records"]:
        key = row["case"], row["budget_s"], row["repeat"], row["variant"]
        if key not in expected_public or key in called:
            raise ValueError("missing/duplicate public measurement")
        called.add(key)
        orders[key[:3]].add(row["order"])
        case = cases[row["case"]]
        move = row["move"]
        if row["error"] is not None or not valid_time(row["elapsed_s"]) or (
            row["elapsed_s"] > row["budget_s"] or not isinstance(move, (list, tuple))
            or len(move) != 2 or any(type(v) is not int or not 0 <= v < case["N"] for v in move)
            or case["board"][move[0]][move[1]]
        ):
            raise ValueError("public protocol/timing failure")
        if type(row["search"]["depth"]) is not int or not 0 <= row["search"]["depth"] <= 6:
            raise ValueError("invalid public completed depth")
    if not public["complete"] or called != expected_public or len(called) != plan["expected_public_records"] or (
        any(order != {0, 1} for order in orders.values())
    ):
        raise ValueError("incomplete public pair grid")
    if public["summary"] != summarize_public(plan, public["records"]):
        raise ValueError("public summary mismatch")
    expected_memory = {(c, v) for c in plan["memory_cases"] for v in VARIANTS}
    memory_seen = set()
    memory_pairs = defaultdict(dict)
    for row in memory["records"]:
        key = row["case"], row["variant"]
        if key not in expected_memory or key in memory_seen:
            raise ValueError("missing/duplicate memory measurement")
        memory_seen.add(key)
        check_result(row)
        if type(row["peak_traced_bytes"]) is not int or row["peak_traced_bytes"] <= 0:
            raise ValueError("invalid traced memory")
        memory_pairs[row["case"]][row["variant"]] = row
    if memory_seen != expected_memory or len(memory_seen) != plan["expected_memory_records"]:
        raise ValueError("incomplete memory grid")
    for values in memory_pairs.values():
        if {r["order"] for r in values.values()} != {0, 1} or any(not r["completed"] for r in values.values()):
            raise ValueError("incomplete memory tree")
        if tree_signature(values["baseline"]) != tree_signature(values["snapshot"]):
            raise ValueError("memory-run tree mismatch")
    return {
        "cases": len(cases), "role_color_cohort_cells": len(counts),
        "fixed_measurements": len(measured),
        "fixed_completed": sum(r["completed"] for r in fixed["records"]),
        "equal_tree_completed_pairs": sum(all(r["completed"] for r in v.values()) for v in pairs.values()),
        "independently_reexecuted_trees": reexecuted,
        "public_calls": len(called), "memory_measurements": len(memory_seen),
        "protocol_failures": 0, "sources_and_previous_evidence_match": check_sources,
        "input_provenance_match": check_sources, "summaries_and_intervals_match": True,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=ROOT / "results_extension")
    args = parser.parse_args(argv)
    data = [json.loads((args.directory / name).read_text(encoding="utf-8"))
            for name in ("plan.json", "fixed_depth.json", "public_calls.json", "memory.json")]
    result = verify(*data)
    result["diagnostic_completed"] = verify_diagnostic(ROOT / "results_extension")
    write_json(args.directory / "verification.json", result)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
