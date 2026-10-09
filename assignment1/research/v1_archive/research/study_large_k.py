"""Frozen score-only large-K pilot: correctness, fixed depths and paired games."""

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
from research.balanced_positions import canonical_key
from research.large_k_scoring import (
    CONFIGS, FAMILIES, VARIANTS, board_oracle, cliff_case, make_cases,
)
from research.study_forks import digest, write_json
from research.study_v2 import ROOT, signature

SOURCES = (
    "gomoku_ai.py", "gomoku_ai_v2.py", "gomoku_ai_large_k.py", "arena.py",
    "gomoku_game.py", "benchmark.py", "benchmark_pvs.py", "pvs_ai.py",
    "research/balanced_positions.py", "research/study_forks.py", "research/study_v2.py",
    "research/large_k_scoring.py", "research/study_large_k.py",
    "research/test_large_k.py", "research/verify_large_k.py",
)
PREVIOUS = tuple(
    f"research/{directory}/{name}.json"
    for directory, names in (
        ("results", ("plan", "fixed_depth", "matches", "verification")),
        ("results_balanced", ("plan", "profiles", "matches", "verification")),
        ("results_extension", ("plan", "fixed_depth", "public_calls", "memory", "verification")),
        ("results_v2", ("plan", "fixed_depth", "memory", "judge", "verification", "final_state")),
    ) for name in names
)


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def old_roots():
    roots = set()
    for filename in ("benchmark", "optimizations", "quality", "advanced"):
        data = json.loads((ROOT / "results" / f"{filename}.json").read_text(encoding="utf-8"))
        for game in data["games"]:
            n, k = game["board"], game["win"]
            board = [[0] * n for _ in range(n)]
            for i, (r, c) in enumerate(game.get("opening", [])):
                board[r][c] = 1 + i % 2
            roots.add(canonical_key(n, k, board))
    for directory in ("results", "results_balanced", "results_extension", "results_v2"):
        plan = json.loads((ROOT / "research" / directory / "plan.json").read_text(encoding="utf-8"))
        for c in plan["cases"]:
            roots.add(canonical_key(c["N"], c["K"], c["board"]))
    return roots


def fixed_search(case, variant, depth):
    ai = VARIANTS[variant](case["player"], case["N"], case["K"])
    _, cells, _, fallback = ai._prepare(case["board"], 30.)
    position = ai.position_class(ai, cells)
    before = digest(signature(position))
    initial_strategic = position.strategic_score
    if initial_strategic != board_oracle(case["board"], case["K"], variant):
        raise AssertionError("initial score differs from independent oracle")
    candidates = ai._ordered_moves(position, ai.player_id, 0)
    started = time.perf_counter()
    ai._deadline = started + 30.
    score, move = ai._search_root(position, depth, fallback)
    elapsed = time.perf_counter() - started
    after = digest(signature(position))
    if after != before or position._undo_stack:
        raise AssertionError("score search failed to restore state/undo stack")
    return {
        "score": score, "move": move, "search": dict(ai.stats), "elapsed_s": elapsed,
        "initial_strategic_score": initial_strategic,
        "candidates_sha256": digest(candidates),
        "cache_sha256": digest({"table": sorted(ai._table.items()),
                                "lines": sorted(ai._line_cache.items())}),
        "before_sha256": before, "after_sha256": after, "undo_stack_empty": True,
    }


def tree_signature(row):
    return {k: row[k] for k in (
        "score", "move", "search", "initial_strategic_score", "candidates_sha256",
        "cache_sha256", "before_sha256", "after_sha256", "undo_stack_empty",
    )}


def diagnostic():
    case = cliff_case()
    rows = {}
    for variant, cls in VARIANTS.items():
        ai = cls(1, case["N"], case["K"])
        position = ai.position_class(ai, [v for row in case["board"] for v in row])
        before = signature(position)
        values = []
        for placed in (False, True):
            if placed:
                position.change(case["move"][0] * case["N"] + case["move"][1], 1, True)
            values.append({"window": position.score, "pattern": position.pattern_score,
                           "strategic": position.strategic_score, "total": position.evaluate(1)})
        position.change(case["move"][0] * case["N"] + case["move"][1], 1, False)
        if signature(position) != before or position._undo_stack:
            raise AssertionError("cliff diagnostic undo failure")
        rows[variant] = {"before": values[0], "after": values[1],
                         "total_delta": values[1]["total"] - values[0]["total"],
                         "strategic_delta": values[1]["strategic"] - values[0]["strategic"]}
    return {"case": case, "variants": rows}


def public_call(case, variant, budget):
    ai = VARIANTS[variant](case["player"], case["N"], case["K"])
    # The stock judge itself copies the board. Observe that actual copy as well.
    unchanged = []
    original = ai.get_move

    def readonly(board, last, limit):
        before = [row[:] for row in board]
        move = original(board, last, limit)
        unchanged.append(board == before)
        return move

    ai.get_move = readonly
    move, elapsed, error = arena.call_get_move(
        ai, case["board"], tuple(case["opening"][-1]), budget)
    failure = error or arena.validate_move(move, case["board"])
    if not failure and (type(move) is not tuple or any(type(v) is not int for v in move)):
        failure = "not an (int,int) tuple"
    if not failure and elapsed > budget:
        failure = "wall-clock timeout"
    if not failure and unchanged != [True]:
        failure = "public input modified"
    return {"move": move, "elapsed_s": elapsed, "error": failure, "search": dict(ai.stats)}


def summarize_fixed(plan, rows):
    cases = {c["id"]: c for c in plan["cases"]}
    groups = defaultdict(lambda: defaultdict(list))
    for r in rows:
        c = cases[r["case"]]
        groups[c["cohort"], c["N"], c["K"], c["family"], r["depth"], r["variant"]][c["id"]].append(r)
    output = []
    for key, by_case in sorted(groups.items()):
        output.append({
            "cohort": key[0], "N": key[1], "K": key[2], "family": key[3],
            "depth": key[4], "variant": key[5], "cases": len(by_case),
            "measurements": sum(map(len, by_case.values())),
            "mean_case_median_ms": statistics.mean(
                statistics.median(r["elapsed_s"] for r in rs) for rs in by_case.values()) * 1000,
            "mean_nodes": statistics.mean(rs[0]["search"]["nodes"] for rs in by_case.values()),
            "mean_q_nodes": statistics.mean(rs[0]["search"]["q_nodes"] for rs in by_case.values()),
        })
    return output


def summarize_public(plan, rows):
    cases = {c["id"]: c for c in plan["cases"]}
    groups = defaultdict(list)
    for r in rows:
        c = cases[r["case"]]
        groups[c["cohort"], c["N"], c["K"], c["family"], r["budget_s"], r["variant"]].append(r)
    return [{"cohort": k[0], "N": k[1], "K": k[2], "family": k[3],
             "budget_s": k[4], "variant": k[5], "calls": len(rs),
             "mean_completed_depth": statistics.mean(r["search"]["depth"] for r in rs),
             "mean_step_ms": statistics.mean(r["elapsed_s"] for r in rs) * 1000,
             "protocol_failures": sum(bool(r["error"]) for r in rs)}
            for k, rs in sorted(groups.items())]


def summarize_games(games):
    groups = defaultdict(list)
    for g in games:
        groups[g["board"], g["win"], g["time_limit_s"], g["variant_a"], g["variant_b"]].append(g)
    rows = []
    for key, group in sorted(groups.items()):
        pairs = defaultdict(list)
        for g in group:
            pairs[g["case"]].append({"win": 1., "draw": .5, "loss": 0.}[g["outcome_a"]])
        if any(len(v) != 2 for v in pairs.values()):
            raise ValueError("complete color pairs required")
        rows.append({
            "N": key[0], "K": key[1], "budget_s": key[2], "variant_a": key[3], "variant_b": key[4],
            "games": len(group), "opening_pairs": len(pairs),
            "wins": sum(g["outcome_a"] == "win" for g in group),
            "draws": sum(g["outcome_a"] == "draw" for g in group),
            "losses": sum(g["outcome_a"] == "loss" for g in group),
            "score_rate": statistics.mean(statistics.mean(v) for v in pairs.values()),
            "informative_pairs": sum(statistics.mean(v) != .5 for v in pairs.values()),
            "mean_total_moves": statistics.mean(len(g["opening"]) + len(g["moves"]) for g in group),
            "on_move_wins": sum(g["winner"] == 1 + len(g["opening"]) % 2 for g in group),
            "protocol_failures": sum(bool(m["error"]) for g in group for m in g["moves"]),
        })
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "research/results_large_k")
    args = parser.parse_args(argv)
    out = args.output_dir.resolve()
    if out.exists():
        parser.error("output exists; preserve evidence and use a new directory")
    excluded = old_roots()
    cases, attempts = make_cases(202609303, excluded=excluded)
    plan = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "seed": 202609303, "python": sys.version, "platform": platform.platform(),
        "configs": CONFIGS, "families": FAMILIES, "cases": cases,
        "trajectory_attempts": attempts, "exclusion_sha256": digest(sorted(excluded)),
        "variants": list(VARIANTS), "depths": [2, 3], "fixed_repeats": 3,
        "times": [.05, .1], "public_repeats": 1, "tree_timeout_s": 30.,
        "match_cases": [c["id"] for c in cases if c["cohort"] == "validation"
                        and (c["N"], c["K"]) in ((9, 6), (15, 7))],
        "variant_pairs": list(itertools.combinations(VARIANTS, 2)),
        "file_sha256": {p: file_hash(ROOT / p) for p in SOURCES},
        "previous_file_sha256": {p: file_hash(ROOT / p) for p in PREVIOUS},
        "notes": "Score-only pilot, no outcome tuning. All variants share the v2 snapshot "
                 "backend, default depth 6, search and tactical switches. Baseline old band; "
                 "no_cliff removes upper cutoff; smooth linear+quadratic throughout. "
                 "All agree on 80 points at count K-2; no count cap. "
                 "32 new roots, disjoint development/validation trajectory seeds, geometric "
                 "dedup and old-root exclusion. Uniform/policy trajectories never use tested AI. "
                 "Fixed depth 2/3, three shuffled repeats, no profiler/tracing; timing excludes "
                 "construction/oracle/prepass/hash checks. Scores/trees may change across variants; "
                 "not an equal-tree speed comparison. Public same-root budgets recorded separately. "
                 "96 complete games on 8 preselected validation roots for (9,6)/(15,7), "
                 "all three pairings, two budgets, exchange AI colors without recoloring the preset. "
                 "Only four independent roots/config/comparison/budget: no confidence interval or "
                 "general-strength claim. K10/K15 fixed/public only, no strength matches. "
                 "Every failure retained and execution stopped. Manual review/release pending.",
    }
    plan["expected_fixed_records"] = len(cases) * 3 * 2 * 3
    plan["expected_public_records"] = len(cases) * 3 * 2
    plan["expected_games"] = len(plan["match_cases"]) * 3 * 2 * 2
    write_json(out / "plan.json", plan)
    write_json(out / "diagnostic.json", {"plan_sha256": digest(plan), **diagnostic()})
    rng = random.Random(plan["seed"])
    fixed = []
    blocks = [(c, d, r) for c in cases for d in plan["depths"]
              for r in range(plan["fixed_repeats"])]
    rng.shuffle(blocks)
    for case, depth, repeat in blocks:
        order = list(VARIANTS)
        rng.shuffle(order)
        for index, variant in enumerate(order):
            row = {"case": case["id"], "depth": depth, "repeat": repeat,
                   "variant": variant, "order": index}
            try:
                row.update(fixed_search(case, variant, depth))
            except Exception as exc:
                row["error"] = repr(exc)
                fixed.append(row)
                write_json(out / "fixed_depth.json", {"plan_sha256": digest(plan),
                                                     "complete": False, "records": fixed})
                raise
            fixed.append(row)
        write_json(out / "fixed_depth.json", {"plan_sha256": digest(plan), "complete": False,
                                             "records": fixed})
        if len(fixed) % 96 == 0:
            print(f"Fixed {len(fixed)}/{plan['expected_fixed_records']}", flush=True)
    write_json(out / "fixed_depth.json", {"plan_sha256": digest(plan), "complete": True,
                                         "records": fixed, "summary": summarize_fixed(plan, fixed)})
    public = []
    blocks = [(c, t) for c in cases for t in plan["times"]]
    rng.shuffle(blocks)
    for case, budget in blocks:
        order = list(VARIANTS)
        rng.shuffle(order)
        for index, variant in enumerate(order):
            row = {"case": case["id"], "budget_s": budget, "variant": variant, "order": index,
                   **public_call(case, variant, budget)}
            public.append(row)
            write_json(out / "public_calls.json", {"plan_sha256": digest(plan), "complete": False,
                                                  "records": public})
            if row["error"]:
                raise RuntimeError("public protocol failure retained; stop")
    write_json(out / "public_calls.json", {"plan_sha256": digest(plan), "complete": True,
                                          "records": public, "summary": summarize_public(plan, public)})
    by_id = {c["id"]: c for c in cases}
    blocks = [(by_id[c], t, a, b) for c in plan["match_cases"] for t in plan["times"]
              for a, b in plan["variant_pairs"]]
    rng.shuffle(blocks)
    games = []
    for case, budget, a, b in blocks:
        legs = [0, 1]
        rng.shuffle(legs)
        for leg in legs:
            g = run_game(case["N"], case["K"], budget, f"{a}_vs_{b}", 6, leg, case["seed"],
                         ai_class=VARIANTS[a], opponent_class=VARIANTS[b], opening=case["opening"])
            g.update(case=case["id"], family=case["family"], variant_a=a, variant_b=b)
            games.append(g)
            write_json(out / "matches.json", {"plan_sha256": digest(plan), "complete": False,
                                             "games": games})
            if any(m["error"] for m in g["moves"]):
                raise RuntimeError("game protocol failure retained; stop")
        if len(games) % 8 == 0:
            print(f"Games {len(games)}/{plan['expected_games']}", flush=True)
    write_json(out / "matches.json", {"plan_sha256": digest(plan), "complete": True,
                                     "games": games, "summary": summarize_games(games)})
    print(f"Saved large-K pilot to {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
