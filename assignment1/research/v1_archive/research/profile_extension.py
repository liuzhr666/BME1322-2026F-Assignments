"""Diagnostic cProfile run, separate from uninstrumented speed measurements."""

import argparse
import cProfile
import hashlib
import json
import pstats
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from benchmark_pvs import state_signature
from gomoku_ai import GomokuAI, _Position, _SearchTimeout
from research.study_forks import ASSIGNMENT, ROOT, digest, write_json

SOURCES = ("gomoku_ai.py", "benchmark_pvs.py", "research/study_forks.py",
           "research/profile_extension.py")


def function_key(key):
    filename, line, name = key
    return [Path(filename).name, line, name]


def profile_case(case, depth):
    ai = GomokuAI(case["player"], case["N"], case["K"])
    _, cells, _, fallback = ai._prepare(case["board"], 10.)
    position = _Position(ai, cells)
    before = state_signature(position)
    profiler = cProfile.Profile()
    started = time.perf_counter()
    ai._deadline = started + 10.
    score = move = None
    completed = True
    try:
        profiler.enable()
        score, move = ai._search_root(position, depth, fallback)
    except _SearchTimeout:
        completed = False
    finally:
        profiler.disable()
    elapsed = time.perf_counter() - started
    if state_signature(position) != before:
        raise AssertionError("profile search did not restore incremental fields")
    functions = []
    for key, (primitive, calls, internal, cumulative, callers) in pstats.Stats(profiler).stats.items():
        functions.append({
            "function": function_key(key), "primitive_calls": primitive, "calls": calls,
            "internal_s": internal, "cumulative_s": cumulative,
            "callers": [{"function": function_key(caller), "counts_and_times": list(values)}
                        for caller, values in callers.items()],
        })
    return {"completed": completed, "score": score, "move": move, "elapsed_s": elapsed,
            "search": dict(ai.stats), "functions": sorted(functions, key=lambda r: r["function"])}


def summarize(records):
    groups = defaultdict(lambda: defaultdict(lambda: [0, 0., 0.]))
    for record in records:
        if not record["completed"]:
            continue
        for row in record["functions"]:
            key = tuple(row["function"])
            values = groups[record["N"], record["K"], record["family"]][key]
            values[0] += row["calls"]
            values[1] += row["internal_s"]
            values[2] += row["cumulative_s"]
    result = []
    for (n, k, family), functions in sorted(groups.items()):
        total_internal = sum(v[1] for v in functions.values())
        rows = [{"function": list(key), "calls": values[0], "internal_s": values[1],
                 "cumulative_s": values[2],
                 "internal_share": values[1] / total_internal if total_internal else 0.}
                for key, values in functions.items()]
        result.append({"N": n, "K": k, "family": family, "total_internal_s": total_internal,
                       "functions": sorted(rows, key=lambda r: r["internal_s"], reverse=True)})
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results_extension")
    args = parser.parse_args(argv)
    out = args.output_dir
    if any((out / name).exists() for name in ("diagnostic_plan.json", "diagnostic.json")):
        parser.error("existing diagnostic evidence; choose a new directory")
    input_path = ROOT / "results_balanced" / "plan.json"
    cases = json.loads(input_path.read_text(encoding="utf-8"))["cases"]
    plan = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(), "cases": cases, "depth": 2,
        "input_sha256": hashlib.sha256(input_path.read_bytes()).hexdigest(),
        "file_sha256": {p: hashlib.sha256((ASSIGNMENT / p).read_bytes()).hexdigest() for p in SOURCES},
        "notes": "All 64 second-pilot roots, no outcome-based selection. Baseline only. "
                 "cProfile instrumentation is diagnostic, not a speed benchmark. "
                 "Internal time excludes subcalls; cumulative times overlap and must not be added. "
                 "Construction/init excluded; 10s search cap, retain partial profiles on timeout.",
    }
    write_json(out / "diagnostic_plan.json", plan)
    records = []
    for case in cases:
        records.append({"case": case["id"], "N": case["N"], "K": case["K"],
                        "family": case["family"], **profile_case(case, plan["depth"])})
        print(f"Diagnostic {len(records)}/{len(cases)}: {case['id']}", flush=True)
    write_json(out / "diagnostic.json",
               {"plan_sha256": digest(plan), "records": records, "summary": summarize(records)})
    print(f"Saved diagnostic to {out.resolve()}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
