"""Audit v2 integration evidence and independently reexecute each measured tree."""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

from gomoku_game import GomokuGame
from research.study_forks import digest, write_json
from research.study_v2 import (
    ROOT, VARIANTS, file_hash, fixed_search, signature, summarize_fixed, tree_signature,
)


def finite_time(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def check_tree(row):
    if (row.get("error") or not finite_time(row["elapsed_s"])
            or row["before_sha256"] != row["after_sha256"] or not row["undo_stack_empty"]):
        raise ValueError("state/timing failure")


def verify_fixed(plan, data, *, recheck=True):
    if data["plan_sha256"] != digest(plan) or not data["complete"]:
        raise ValueError("fixed plan/completion mismatch")
    cases = {c["id"]: c for c in plan["cases"]}
    expected = {(c, d, r, v) for c in cases for d in plan["depths"]
                for r in range(plan["fixed_repeats"]) for v in VARIANTS}
    seen, pairs, references = set(), defaultdict(dict), {}
    for row in data["records"]:
        key = row["case"], row["depth"], row["repeat"], row["variant"]
        if key not in expected or key in seen:
            raise ValueError("missing/duplicate fixed measurement")
        seen.add(key)
        check_tree(row)
        case = cases[row["case"]]
        if type(row["move"]) is not int or not 0 <= row["move"] < case["N"] ** 2:
            raise ValueError("invalid fixed move")
        r, c = divmod(row["move"], case["N"])
        if case["board"][r][c]:
            raise ValueError("occupied fixed move")
        pairs[key[:3]][row["variant"]] = row
        reference_key = row["case"], row["depth"], row["variant"]
        if reference_key not in references:
            if recheck:
                references[reference_key] = fixed_search(case, row["variant"], row["depth"])
            else:
                cls, pos_cls = VARIANTS[row["variant"]]
                ai = cls(case["player"], case["N"], case["K"])
                pos = pos_cls(ai, [v for line in case["board"] for v in line])
                if row["before_sha256"] != digest(signature(pos)):
                    raise ValueError("root state differs from frozen input")
                references[reference_key] = row
        if tree_signature(row) != tree_signature(references[reference_key]):
            raise ValueError("independent tree/repeat mismatch")
    if seen != expected:
        raise ValueError("incomplete fixed grid")
    for pair in pairs.values():
        if ({row["order"] for row in pair.values()} != {0, 1}
                or tree_signature(pair["v1"]) != tree_signature(pair["v2"])):
            raise ValueError("equal-tree/order mismatch")
    if data["summary"] != summarize_fixed(plan, data["records"]):
        raise ValueError("fixed summary mismatch")
    return references, {"fixed_measurements": len(seen), "equal_tree_pairs": len(pairs),
                        "independently_reexecuted_trees": len(references) if recheck else 0}


def verify_memory(plan, data, references):
    if data["plan_sha256"] != digest(plan) or not data["complete"]:
        raise ValueError("memory plan/completion mismatch")
    expected = {(c, m, r, v) for c in plan["memory_cases"] for m in plan["memory_modes"]
                for r in range(plan["memory_repeats"]) for v in VARIANTS}
    seen, pairs = set(), defaultdict(dict)
    for row in data["records"]:
        key = row["case"], row["mode"], row["repeat"], row["variant"]
        if key not in expected or key in seen:
            raise ValueError("missing/duplicate memory measurement")
        seen.add(key)
        check_tree(row)
        if row["returncode"] or type(row["pid"]) is not int or row["pid"] <= 0:
            raise ValueError("memory child process failed")
        peak = row["peak_traced_bytes"]
        if key[1] == "traced":
            if type(peak) is not int or peak <= 0:
                raise ValueError("invalid traced peak")
        elif peak is not None:
            raise ValueError("process-only sample unexpectedly traced")
        if "Windows" in plan["platform"]:
            for field in ("process_before", "process_at_search_end"):
                values = row[field]
                if not values or any(type(v) is not int or v <= 0 for v in values.values()):
                    raise ValueError("invalid Windows process memory")
                if values["peak_working_set"] < values["working_set"]:
                    raise ValueError("process peak below working set")
        ref = references[row["case"], plan["memory_depth"], row["variant"]]
        if tree_signature(row) != tree_signature(ref):
            raise ValueError("memory tree differs from timing tree")
        pairs[key[:3]][row["variant"]] = row
    if seen != expected:
        raise ValueError("incomplete memory grid")
    if any({r["order"] for r in p.values()} != {0, 1} for p in pairs.values()):
        raise ValueError("memory pair order mismatch")
    return len(seen)


def verify_judge(plan, data):
    if data["plan_sha256"] != digest(plan) or not data["complete"]:
        raise ValueError("judge plan/completion mismatch")
    specs = {s["id"]: s for s in plan["judge_specs"]}
    seen, calls = set(), 0
    for row in data["records"]:
        if row["id"] not in specs or row["id"] in seen or row["returncode"]:
            raise ValueError("missing/duplicate/failed judge invocation")
        seen.add(row["id"])
        spec = specs[row["id"]]
        budget = 5. if spec["budget_s"] is None else spec["budget_s"]
        if (len(row["games"]) != 2 or ("--time" in row["argv"]) != (spec["budget_s"] is not None)):
            raise ValueError("stock default/swap coverage mismatch")
        for i, saved in enumerate(row["games"], 1):
            candidate_color = str(1 if i == 1 else 2)
            if saved["number"] != i or saved["names"][candidate_color] != "WindowSearchV2":
                raise ValueError("candidate color/name mismatch")
            game = GomokuGame(spec["N"], spec["K"])
            for call in saved["calls"]:
                if (call["error"] or call["legal_error"] or call["budget_s"] != budget
                        or not finite_time(call["elapsed_s"]) or call["elapsed_s"] > budget
                        or call["player"] != game.current_player):
                    raise ValueError("judge protocol/timing failure")
                game.play(tuple(call["move"]))
                calls += 1
            expected_reason = "board full" if game.winner == 0 else f"{spec['K']}-in-a-row"
            if (not game.finished or game.winner != saved["winner"]
                    or saved["reason"] != expected_reason or saved["moves"] != len(saved["calls"])):
                raise ValueError("judge outcome disagrees with independent replay")
    if seen != set(specs):
        raise ValueError("incomplete judge invocation grid")
    return len(seen) * 2, calls


def verify(directory, *, recheck=True):
    def read(name):
        return json.loads((directory / name).read_text(encoding="utf-8"))

    plan = read("plan.json")
    for name, expected in plan["clean_file_sha256"].items():
        if file_hash(ROOT / name) != expected:
            raise ValueError(f"source/previous evidence changed: {name}")
    acceptance = read("acceptance.json")
    if (not acceptance["complete"] or not acceptance["clean_manifest_matches"]
            or acceptance["unit_tests"]["returncode"] or not acceptance["unit_tests"]["tests"]
            or any(c["returncode"] for c in acceptance["checks"])):
        raise ValueError("clean acceptance incomplete or failed")
    for check in acceptance["checks"]:
        if "record" in check:
            game = GomokuGame(check["record"]["board_size"], check["record"]["win_length"])
            for move in check["record"]["moves"]:
                game.play(tuple(move))
            if not game.finished:
                raise ValueError("CLI record does not replay to a finished game")
    references, result = verify_fixed(plan, read("fixed_depth.json"), recheck=recheck)
    result["memory_measurements"] = verify_memory(plan, read("memory.json"), references)
    result["judge_games"], result["judge_timed_moves"] = verify_judge(plan, read("judge.json"))
    if (directory / "course_files.json").exists() and not all(read("course_files.json").values()):
        raise ValueError("stock course bytes mismatch")
    result.update(
        cases=len(plan["cases"]), unit_tests=acceptance["unit_tests"]["tests"],
        protocol_failures=0, source_and_previous_evidence_match=True,
        clean_directory_and_isolated_candidate_passed=True,
        manual_review="pending", release="not performed",
    )
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=ROOT / "research/results_v2")
    args = parser.parse_args(argv)
    output = args.directory / "verification.json"
    if output.exists():
        parser.error("verification output exists; preserve it and use another copied directory")
    result = verify(args.directory)
    write_json(output, result)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
