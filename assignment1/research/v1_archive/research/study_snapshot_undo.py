"""Equal-tree timing, fresh validation roots, public budgets and memory tradeoff."""

import argparse
import hashlib
import json
import math
import platform
import random
import statistics
import sys
import time
import tracemalloc
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import arena
from benchmark_pvs import state_signature
from gomoku_ai import _Position, _SearchTimeout
from research.balanced_positions import canonical_key, make_cases
from research.snapshot_undo import VARIANTS
from research.study_balanced_forks import previous_roots
from research.study_forks import ASSIGNMENT, ROOT, digest, write_json

SOURCES = (
    "arena.py", "gomoku_ai.py", "gomoku_game.py", "benchmark_pvs.py",
    "research/study_forks.py", "research/balanced_positions.py",
    "research/study_balanced_forks.py", "research/profile_extension.py",
    "research/snapshot_undo.py", "research/test_snapshot_undo.py",
    "research/study_snapshot_undo.py", "research/verify_snapshot_undo.py",
    "research/test_snapshot_study.py",
)
EVIDENCE = tuple(
    f"research/{directory}/{name}.json"
    for directory, names in (
        ("results", ("plan", "fixed_depth", "matches")),
        ("results_balanced", ("plan", "profiles", "matches")),
        ("results_extension", ("diagnostic_plan", "diagnostic")),
    )
    for name in names
)


def input_cases(seed, count):
    old = json.loads((ROOT / "results_balanced" / "plan.json").read_text(encoding="utf-8"))["cases"]
    excluded = previous_roots()
    excluded.update(canonical_key(c["N"], c["K"], c["board"]) for c in old)
    fresh, attempts = make_cases(seed, count, excluded=excluded)
    if {c["seed"] for c in old} & {c["seed"] for c in fresh}:
        raise ValueError("validation source seeds overlap development trajectories")
    cases = []
    for cohort, rows in (("development", old), ("validation", fresh)):
        for row in rows:
            cases.append({**row, "source_id": row["id"], "id": cohort + "/" + row["id"],
                          "cohort": cohort})
    return cases, attempts, digest(sorted(excluded))


def fixed_search(case, cls, depth):
    ai = cls(case["player"], case["N"], case["K"])
    _, cells, _, fallback = ai._prepare(case["board"], 10.)
    position = getattr(ai, "position_class", _Position)(ai, cells)
    before = digest(state_signature(position))
    candidates = ai._ordered_moves(position, ai.player_id, 0)
    started = time.perf_counter()
    ai._deadline = started + 10.
    completed = True
    score = move = None
    try:
        score, move = ai._search_root(position, depth, fallback)
    except _SearchTimeout:
        completed = False
    elapsed = time.perf_counter() - started
    peak_traced = tracemalloc.get_traced_memory()[1] if tracemalloc.is_tracing() else None
    after = digest(state_signature(position))
    stack_empty = not getattr(position, "_undo_stack", [])
    if after != before or not stack_empty:
        raise AssertionError("incremental state/undo stack failed to restore")
    caches = {"table": sorted(ai._table.items()), "lines": sorted(ai._line_cache.items())}
    return {"completed": completed, "score": score, "move": move, "elapsed_s": elapsed,
            "search": dict(ai.stats), "candidates_sha256": digest(candidates),
            "cache_sha256": digest(caches), "before_sha256": before, "after_sha256": after,
            "undo_stack_empty": stack_empty, "peak_undo_depth": getattr(position, "peak_undo_depth", 0),
            "peak_search_traced_bytes": peak_traced}


def tree_signature(row):
    return (row["score"], row["move"], row["search"], row["candidates_sha256"], row["cache_sha256"])


def public_call(case, cls, budget):
    ai = cls(case["player"], case["N"], case["K"])
    board = [row[:] for row in case["board"]]
    move, elapsed, error = arena.call_get_move(ai, board, tuple(case["opening"][-1]), budget)
    failure = error or arena.validate_move(move, case["board"])
    if not failure and (type(move) is not tuple or any(type(v) is not int for v in move)):
        failure = "not an (int, int) tuple"
    if not failure and elapsed > budget:
        failure = "wall-clock timeout"
    if board != case["board"]:
        failure = "input board changed"
    return {"move": move, "elapsed_s": elapsed, "error": failure, "search": dict(ai.stats)}


def summarize_fixed(plan, rows):
    cases = {c["id"]: c for c in plan["cases"]}
    groups = defaultdict(lambda: defaultdict(list))
    for row in rows:
        c = cases[row["case"]]
        key = c["cohort"], c["N"], c["K"], c["family"], row["depth"]
        groups[key][row["case"], row["repeat"]].append(row)
    output = []
    for key, blocks in sorted(groups.items()):
        times = defaultdict(lambda: defaultdict(list))
        ratios = defaultdict(list)
        completed = 0
        for (case_id, _), pair in blocks.items():
            values = {r["variant"]: r for r in pair}
            if set(values) != set(VARIANTS):
                raise ValueError("incomplete fixed-depth pair")
            if not all(r["completed"] for r in pair):
                continue
            if tree_signature(values["baseline"]) != tree_signature(values["snapshot"]):
                raise ValueError("equal-tree signature mismatch")
            completed += 1
            for variant, row in values.items():
                times[variant][case_id].append(row["elapsed_s"])
            ratios[case_id].append(values["snapshot"]["elapsed_s"] / values["baseline"]["elapsed_s"])
        logs = [math.log(statistics.median(rs)) for _, rs in sorted(ratios.items())]
        rng = random.Random(plan["seed"])
        samples = sorted(math.exp(sum(rng.choices(logs, k=len(logs))) / len(logs))
                         for _ in range(5000)) if logs else []
        output.append({
            "cohort": key[0], "N": key[1], "K": key[2], "family": key[3], "depth": key[4],
            "pairs": len(blocks), "completed_pairs": completed, "cases": len(ratios),
            "mean_case_median_ms": {
                v: statistics.mean(statistics.median(ts) for ts in times[v].values()) * 1000
                if times[v] else None for v in VARIANTS},
            "geomean_paired_ratio": math.exp(statistics.mean(logs)) if logs else None,
            "case_bootstrap_ratio_95": [samples[125], samples[4874]] if samples else None,
        })
    return output


def summarize_public(plan, rows):
    cases = {c["id"]: c for c in plan["cases"]}
    groups = defaultdict(list)
    for row in rows:
        c = cases[row["case"]]
        groups[c["cohort"], c["N"], c["K"], c["family"], row["budget_s"], row["variant"]].append(row)
    return [{"cohort": key[0], "N": key[1], "K": key[2], "family": key[3],
             "budget_s": key[4], "variant": key[5], "calls": len(group),
             "mean_step_ms": statistics.mean(r["elapsed_s"] for r in group) * 1000,
             "mean_completed_depth": statistics.mean(r["search"]["depth"] for r in group),
             "first_depth_completed": sum(r["search"]["depth"] >= 1 for r in group),
             "protocol_failures": sum(bool(r["error"]) for r in group)}
            for key, group in sorted(groups.items())]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=302609301)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results_extension")
    args = parser.parse_args(argv)
    out = args.output_dir
    if any((out / name).exists() for name in ("plan.json", "fixed_depth.json", "public_calls.json", "memory.json")):
        parser.error("existing optimization evidence; choose a new directory")
    cases, attempts, excluded_hash = input_cases(args.seed, 4)
    memory_cases = {}
    for case in sorted(cases, key=lambda c: c["id"]):
        memory_cases.setdefault((case["cohort"], case["N"], case["K"], case["family"]), case["id"])
    plan = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(), "seed": args.seed,
        "python": sys.version, "platform": platform.platform(),
        "cases": cases, "per_color": 4, "validation_trajectory_attempts": attempts,
        "exclusion_sha256": excluded_hash, "depths": [2, 3], "fixed_repeats": 5,
        "times": [.1, .3], "public_repeats": 3, "timeout_s": 10.,
        "memory_cases": sorted(memory_cases.values()), "memory_depth": 2,
        "file_sha256": {p: hashlib.sha256((ASSIGNMENT / p).read_bytes()).hexdigest() for p in SOURCES},
        "previous_file_sha256": {p: hashlib.sha256((ASSIGNMENT / p).read_bytes()).hexdigest() for p in EVIDENCE},
        "notes": "Same candidate/order/evaluation/extension and public schedule. Only undo mechanism "
                 "changes. All 64 diagnostic development roots, plus 64 fresh independent-policy roots "
                 "with disjoint source seeds and canonical boards. Five shuffled fixed-depth pairs; "
                 "construction/init/candidate prepass/hash validation excluded from timing. "
                 "Require equal values, moves, full search statistics and TT/line caches. "
                 "No cProfile/tracemalloc during speed or public timing. Bootstrap whole cases after "
                 "median of five paired ratios; separate cohort/configuration/role/depth. "
                 "Primary work-bearing strata none/opponent_only; retain own_only/both controls. "
                 "Memory sample is first ID per cohort/config/role, traced separately including "
                 "construction and initial-state check, sampled before post-search serialization; "
                 "not process RSS. No playing-strength matches in this study.",
    }
    plan["expected_fixed_records"] = len(cases) * len(VARIANTS) * len(plan["depths"]) * plan["fixed_repeats"]
    plan["expected_public_records"] = len(cases) * len(VARIANTS) * len(plan["times"]) * plan["public_repeats"]
    plan["expected_memory_records"] = len(plan["memory_cases"]) * len(VARIANTS)
    write_json(out / "plan.json", plan)
    plan_hash = digest(plan)
    rng = random.Random(args.seed)
    fixed = []
    for case in cases:
        for depth in plan["depths"]:
            for repeat in range(plan["fixed_repeats"]):
                order = list(VARIANTS)
                rng.shuffle(order)
                pair = []
                for index, variant in enumerate(order):
                    row = {"case": case["id"], "depth": depth, "repeat": repeat,
                           "variant": variant, "order": index,
                           **fixed_search(case, VARIANTS[variant], depth)}
                    pair.append(row)
                    fixed.append(row)
                if all(r["completed"] for r in pair) and tree_signature(pair[0]) != tree_signature(pair[1]):
                    write_json(out / "fixed_depth.json",
                               {"plan_sha256": plan_hash, "complete": False, "records": fixed})
                    raise RuntimeError("tree mismatch saved; stop without deleting evidence")
        write_json(out / "fixed_depth.json",
                   {"plan_sha256": plan_hash, "complete": False, "records": fixed})
        print(f"Fixed {len(fixed)}/{plan['expected_fixed_records']}: {case['id']}", flush=True)
    write_json(out / "fixed_depth.json",
               {"plan_sha256": plan_hash, "complete": True, "records": fixed,
                "summary": summarize_fixed(plan, fixed)})
    public = []
    blocks = [(c, t, r) for c in cases for t in plan["times"] for r in range(plan["public_repeats"])]
    rng.shuffle(blocks)
    for case, budget, repeat in blocks:
        order = list(VARIANTS)
        rng.shuffle(order)
        for index, variant in enumerate(order):
            row = {"case": case["id"], "budget_s": budget, "repeat": repeat,
                   "variant": variant, "order": index, **public_call(case, VARIANTS[variant], budget)}
            public.append(row)
            if row["error"]:
                write_json(out / "public_calls.json",
                           {"plan_sha256": plan_hash, "complete": False, "records": public})
                raise RuntimeError("public protocol failure saved; stop")
        if len(public) % 64 == 0:
            write_json(out / "public_calls.json",
                       {"plan_sha256": plan_hash, "complete": False, "records": public})
            print(f"Public {len(public)}/{plan['expected_public_records']}", flush=True)
    write_json(out / "public_calls.json",
               {"plan_sha256": plan_hash, "complete": True, "records": public,
                "summary": summarize_public(plan, public)})
    memory = []
    by_id = {c["id"]: c for c in cases}
    for case_id in plan["memory_cases"]:
        order = list(VARIANTS)
        rng.shuffle(order)
        for index, variant in enumerate(order):
            tracemalloc.start()
            try:
                result = fixed_search(by_id[case_id], VARIANTS[variant], plan["memory_depth"])
                peak = result["peak_search_traced_bytes"]
            finally:
                tracemalloc.stop()
            memory.append({"case": case_id, "variant": variant, "order": index,
                           "peak_traced_bytes": peak, **result})
    write_json(out / "memory.json", {"plan_sha256": plan_hash, "records": memory})
    print(f"Saved complete snapshot study to {out.resolve()}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
