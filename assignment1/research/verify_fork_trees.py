"""Supplement frozen fork audits with fresh fixed-depth tree reexecution."""

import argparse
import hashlib
import json
import time
from pathlib import Path

from benchmark_pvs import state_signature
from gomoku_ai import _Position, _SearchTimeout
from research.fork_split import VARIANTS
from research.study_forks import ASSIGNMENT, digest
from research.verify_balanced_forks import verify as verify_balanced
from research.verify_forks import verify as verify_pilot

PILOT_FIELDS = ("score", "move", "root_candidates", "nodes", "q_nodes", "tt_hits")
BALANCED_FIELDS = ("score", "move", "root_candidates", "nodes", "q_nodes", "state_restored")


def reexecute_tree(case, variant, depth, *, balanced=False):
    """Rebuild one tree, not a historical timing or deadline-limited public call."""
    ai = VARIANTS[variant](case["player"], case["N"], case["K"])
    _, cells, _, fallback = ai._prepare(case["board"], 5.0)
    position = _Position(ai, cells)
    before = state_signature(position), tuple(sorted(position.empty))
    ai._deadline = time.perf_counter() + 30.0
    try:
        candidates = ai._ordered_moves(position, ai.player_id, 0)
        preferred = candidates[0] if balanced and candidates else fallback
        score, move = ai._search_root(position, depth, preferred)
    except _SearchTimeout as exc:
        raise ValueError("tree reexecution timed out; result could not be verified") from exc
    if (state_signature(position), tuple(sorted(position.empty))) != before:
        raise ValueError("tree reexecution did not restore position state")
    return {"score": score, "move": move, "root_candidates": len(candidates),
            "nodes": ai.stats["nodes"], "q_nodes": ai.stats["q_nodes"],
            "tt_hits": ai.stats["tt_hits"], "state_restored": True}


def verify_trees(plan, data, *, balanced=False):
    """Check every completed record against a fresh case/variant/depth reference."""
    if data["plan_sha256"] != digest(plan):
        raise ValueError("tree records changed their plan")
    cases = {case["id"]: case for case in plan["cases"]}
    if len(cases) != len(plan["cases"]):
        raise ValueError("duplicate tree case")
    depths = (plan["root_depth"],) if balanced else plan["depths"]
    expected = {(case, variant, depth, repeat) for case in cases for variant in VARIANTS
                for depth in depths for repeat in range(plan["repeats"])}
    fields = BALANCED_FIELDS if balanced else PILOT_FIELDS
    seen, references = set(), {}
    verified = incomplete = 0
    for row in data["records"]:
        depth = plan["root_depth"] if balanced else row["depth"]
        key = row["case"], row["variant"], depth, row["repeat"]
        if key not in expected or key in seen:
            raise ValueError("unexpected or duplicate tree measurement")
        seen.add(key)
        if type(row["completed"]) is not bool:
            raise ValueError("completed flag must be a boolean")
        if not row["completed"]:
            if row["score"] is not None or row["move"] is not None:
                raise ValueError("unfinished tree presented a result")
            incomplete += 1
            continue
        reference_key = key[:3]
        if reference_key not in references:
            references[reference_key] = reexecute_tree(
                cases[row["case"]], row["variant"], depth, balanced=balanced
            )
        reference = references[reference_key]
        for field in fields:
            if type(row[field]) is not type(reference[field]) or row[field] != reference[field]:
                raise ValueError(f"tree reexecution mismatch: {key}, field {field}")
        verified += 1
    if seen != expected:
        raise ValueError("incomplete tree measurement grid")
    return {
        "measurements": len(seen), "completed_records_verified": verified,
        "incomplete_records_not_semantically_verified": incomplete,
        "independently_reexecuted_trees": len(references), "checked_fields": list(fields),
        "historical_timings_or_public_moves_reexecuted": False,
        "references": [
            {"case": case, "variant": variant, "depth": depth,
             **{field: result[field] for field in fields}}
            for (case, variant, depth), result in sorted(references.items())
        ],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True,
                        help="fresh supplemental JSON; existing evidence is never overwritten")
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("output already exists; choose a fresh file")
    root = ASSIGNMENT / "research"
    datasets = []
    hashes = {}
    for directory, measurement in (("results", "fixed_depth.json"),
                                   ("results_balanced", "profiles.json")):
        paths = [root / directory / name for name in ("plan.json", measurement, "matches.json")]
        datasets.append([json.loads(path.read_text(encoding="utf-8")) for path in paths])
        for path in paths:
            hashes[str(path.relative_to(ASSIGNMENT))] = hashlib.sha256(path.read_bytes()).hexdigest()
    for path in (Path(__file__), ASSIGNMENT / "gomoku_ai.py",
                 ASSIGNMENT / "benchmark_pvs.py", root / "fork_split.py",
                 root / "verify_forks.py", root / "verify_balanced_forks.py"):
        hashes[str(path.relative_to(ASSIGNMENT))] = hashlib.sha256(path.read_bytes()).hexdigest()
    result = {
        "method": "Fresh fixed-depth execution of the frozen implementation, not a separate "
                  "optimal-play oracle or reproduction of historical wall-clock timings.",
        "input_and_source_sha256": hashes,
        "pilot_legacy_audit": verify_pilot(*datasets[0]),
        "balanced_legacy_audit": verify_balanced(*datasets[1]),
        "pilot_trees": verify_trees(*datasets[0][:2]),
        "balanced_trees": verify_trees(*datasets[1][:2], balanced=True),
    }
    if any(hashlib.sha256((ASSIGNMENT / name).read_bytes()).hexdigest() != before
           for name, before in hashes.items()):
        raise ValueError("source or evidence changed during reexecution")
    result["source_and_input_unchanged"] = True
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print(json.dumps({key: {field: value for field, value in data.items() if field != "references"}
                      for key, data in result.items() if key.endswith("_trees")},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
