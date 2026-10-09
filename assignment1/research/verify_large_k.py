"""Independent large-K pilot audit: input replay, score oracle and tree reexecution."""

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from gomoku_game import GomokuGame
from research.balanced_positions import canonical_key, window_tactics
from research.large_k_scoring import VARIANTS, board_oracle, make_cases
from research.study_forks import digest, write_json
from research.study_large_k import (
    PREVIOUS, ROOT, SOURCES, diagnostic, file_hash, fixed_search, old_roots,
    summarize_fixed, summarize_games, summarize_public, tree_signature,
)


def finite_time(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def check_move(move, board):
    if not isinstance(move, (tuple, list)) or len(move) != 2:
        raise ValueError("invalid move shape")
    n = len(board)
    if any(type(v) is not int or not 0 <= v < n for v in move) or board[move[0]][move[1]]:
        raise ValueError("illegal move")


def verify(plan, fixed, public, matches, *, check_sources=True, recheck_trees=True):
    if check_sources:
        if set(plan["file_sha256"]) != set(SOURCES) or set(plan["previous_file_sha256"]) != set(PREVIOUS):
            raise ValueError("source/evidence hash grid mismatch")
        for mapping in (plan["file_sha256"], plan["previous_file_sha256"]):
            for name, expected in mapping.items():
                if file_hash(ROOT / name) != expected:
                    raise ValueError(f"source/evidence changed: {name}")
        # The v2 frozen manifest also binds all prior v1/three-round source/evidence.
        previous = json.loads((ROOT / "research/results_v2/plan.json").read_text(encoding="utf-8"))
        for name, expected in previous["clean_file_sha256"].items():
            if file_hash(ROOT / name) != expected:
                raise ValueError(f"previous frozen source/evidence changed: {name}")
        excluded = old_roots()
        if digest(sorted(excluded)) != plan["exclusion_sha256"]:
            raise ValueError("previous-root exclusion mismatch")
        cases, attempts = make_cases(plan["seed"], excluded=excluded)
        if cases != plan["cases"] or attempts != plan["trajectory_attempts"]:
            raise ValueError("independent input provenance mismatch")
    cases = {c["id"]: c for c in plan["cases"]}
    if len(cases) != len(plan["cases"]):
        raise ValueError("duplicate input ID")
    seen_roots = set()
    counts = Counter()
    seeds = defaultdict(set)
    for case in cases.values():
        game = GomokuGame(case["N"], case["K"])
        for move in case["opening"]:
            game.play(tuple(move))
        if game.finished or game.board != case["board"] or game.current_player != case["player"]:
            raise ValueError("input disagrees with legal trajectory replay")
        if case["tactics"] != window_tactics(game.board, case["K"]) or any(case["tactics"]["immediate"]):
            raise ValueError("input tactical labels mismatch")
        key = canonical_key(case["N"], case["K"], case["board"])
        if key in seen_roots:
            raise ValueError("geometrically duplicate input")
        seen_roots.add(key)
        counts[case["cohort"], case["N"], case["K"], case["family"], case["player"]] += 1
        seeds[case["cohort"]].add(case["seed"])
    expected_strata = {(cohort, n, k, family, player) for cohort in ("development", "validation")
                       for n, k in plan["configs"] for family in plan["families"] for player in (1, 2)}
    if set(counts) != expected_strata or any(v != 1 for v in counts.values()):
        raise ValueError("input role/color/cohort quota mismatch")
    if seeds["development"] & seeds["validation"]:
        raise ValueError("trajectory source seeds overlap")
    for data in (fixed, public, matches):
        if data["plan_sha256"] != digest(plan) or not data["complete"]:
            raise ValueError("plan/completion mismatch")
    expected_fixed = {(c, d, r, v) for c in cases for d in plan["depths"]
                      for r in range(plan["fixed_repeats"]) for v in VARIANTS}
    seen, blocks, references = set(), defaultdict(dict), {}
    for row in fixed["records"]:
        key = row["case"], row["depth"], row["repeat"], row["variant"]
        if key not in expected_fixed or key in seen:
            raise ValueError("missing/duplicate fixed record")
        seen.add(key)
        if (row.get("error") or not finite_time(row["elapsed_s"])
                or row["before_sha256"] != row["after_sha256"] or not row["undo_stack_empty"]):
            raise ValueError("fixed state/timing failure")
        c = cases[row["case"]]
        if type(row["move"]) is not int:
            raise ValueError("invalid fixed move")
        check_move(divmod(row["move"], c["N"]), c["board"])
        if row["initial_strategic_score"] != board_oracle(c["board"], c["K"], row["variant"]):
            raise ValueError("initial score differs from independent oracle")
        reference_key = row["case"], row["depth"], row["variant"]
        if reference_key not in references:
            references[reference_key] = (fixed_search(c, row["variant"], row["depth"])
                                         if recheck_trees else row)
        if tree_signature(row) != tree_signature(references[reference_key]):
            raise ValueError("independent tree/repeat mismatch")
        blocks[key[:3]][row["variant"]] = row
    if seen != expected_fixed or len(seen) != plan["expected_fixed_records"]:
        raise ValueError("incomplete fixed grid")
    for values in blocks.values():
        if {r["order"] for r in values.values()} != {0, 1, 2}:
            raise ValueError("fixed variant order mismatch")
        # Only the score changed; initialization's candidate selection still agrees.
        if len({r["candidates_sha256"] for r in values.values()}) != 1:
            raise ValueError("initial candidate set/order changed outside the score")
    if fixed["summary"] != summarize_fixed(plan, fixed["records"]):
        raise ValueError("fixed summary mismatch")
    expected_public = {(c, t, v) for c in cases for t in plan["times"] for v in VARIANTS}
    called, blocks = set(), defaultdict(list)
    for row in public["records"]:
        key = row["case"], row["budget_s"], row["variant"]
        if key not in expected_public or key in called:
            raise ValueError("missing/duplicate public record")
        called.add(key)
        if row["error"] or not finite_time(row["elapsed_s"]) or row["elapsed_s"] > row["budget_s"]:
            raise ValueError("public protocol/timing failure")
        check_move(row["move"], cases[row["case"]]["board"])
        blocks[key[:2]].append(row)
    if called != expected_public or len(called) != plan["expected_public_records"]:
        raise ValueError("incomplete public grid")
    if any({r["order"] for r in rs} != {0, 1, 2} for rs in blocks.values()):
        raise ValueError("public variant order mismatch")
    if public["summary"] != summarize_public(plan, public["records"]):
        raise ValueError("public summary mismatch")
    expected_games = {(c, t, a, b, color) for c in plan["match_cases"] for t in plan["times"]
                      for a, b in plan["variant_pairs"] for color in (1, 2)}
    played, moves = set(), 0
    for g in matches["games"]:
        key = g["case"], g["time_limit_s"], g["variant_a"], g["variant_b"], g["a_color"]
        if key not in expected_games or key in played:
            raise ValueError("missing/duplicate match/color pair")
        played.add(key)
        c = cases[g["case"]]
        if (g["opening"] != c["opening"] or (g["board"], g["win"]) != (c["N"], c["K"])
                or g["depth"] != 6 or g["seed"] != c["seed"]):
            raise ValueError("match preset/configuration mismatch")
        expected_agents = [
            f"{VARIANTS[name].__module__}.{VARIANTS[name].__name__}"
            for name in (g["variant_a"], g["variant_b"])]
        if [g["agent_a"], g["agent_b"]] != expected_agents:
            raise ValueError("match algorithm identity mismatch")
        game = GomokuGame(c["N"], c["K"])
        for move in g["opening"]:
            game.play(tuple(move))
        for row in g["moves"]:
            if (row["player"] != game.current_player or row["ply"] != game.move_count + 1
                    or row["error"] or not finite_time(row["elapsed_s"])
                    or row["elapsed_s"] > g["time_limit_s"]):
                raise ValueError("match protocol/timing failure")
            game.play(tuple(row["move"]))
            moves += 1
        outcome = "draw" if game.winner == 0 else "win" if game.winner == g["a_color"] else "loss"
        reason = "board full" if game.winner == 0 else f"{c['K']}-in-a-row"
        if (not game.finished or g["winner"] != game.winner or g["outcome_a"] != outcome
                or g["reason"] != reason):
            raise ValueError("outcome disagrees with independent replay")
    if played != expected_games or len(played) != plan["expected_games"]:
        raise ValueError("incomplete match grid")
    if matches["summary"] != summarize_games(matches["games"]):
        raise ValueError("match summary mismatch")
    return {
        "cases": len(cases), "fixed_measurements": len(seen),
        "independently_reexecuted_trees": len(references) if recheck_trees else 0,
        "public_calls": len(called), "replayed_games": len(played), "timed_moves": moves,
        "score_oracle_checked": True, "input_provenance_match": check_sources,
        "sources_and_previous_evidence_match": check_sources, "protocol_failures": 0,
        "manual_review": "pending", "default_or_tag_changed": False,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=ROOT / "research/results_large_k")
    args = parser.parse_args(argv)
    output = args.directory / "verification.json"
    if output.exists():
        parser.error("verification exists; preserve it and use a copied directory")
    data = [json.loads((args.directory / name).read_text(encoding="utf-8"))
            for name in ("plan.json", "fixed_depth.json", "public_calls.json", "matches.json")]
    diag = json.loads((args.directory / "diagnostic.json").read_text(encoding="utf-8"))
    if diag != {"plan_sha256": digest(data[0]), **diagnostic()}:
        raise ValueError("cliff diagnostic mismatch")
    result = verify(*data)
    write_json(output, result)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
