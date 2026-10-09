"""Freeze and sequentially accept the standalone v2 candidate, without releasing it."""

import argparse
import contextlib
import ctypes
import gc
import hashlib
import io
import json
import math
import os
import platform
import random
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import tracemalloc
import zipfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import arena
from benchmark_pvs import state_signature
from gomoku_ai import GomokuAI as V1AI, _Position
from gomoku_ai_v2 import GomokuAI as V2AI, _SnapshotPosition
from research.study_forks import digest, write_json

ROOT = Path(__file__).resolve().parents[1]
VARIANTS = {"v1": (V1AI, _Position), "v2": (V2AI, _SnapshotPosition)}
TESTS = (
    "test_gomoku", "test_enhancements", "test_search_quality", "test_advanced",
    "test_improvements", "test_pvs", "test_verification", "test_ui",
    "research.test_fork_split", "research.test_balanced_forks",
    "research.test_snapshot_undo", "research.test_snapshot_study", "research.test_v2",
)


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def signature(position):
    # The old signature does not include the empty-cell set.
    return state_signature(position), tuple(sorted(position.empty))


def tree_signature(row):
    return tuple(row[k] for k in (
        "score", "move", "search", "candidates_sha256", "cache_sha256",
        "before_sha256", "after_sha256", "undo_stack_empty",
    ))


def fixed_search(case, variant, depth, *, traced=False, sample_process=False):
    cls, position_cls = VARIANTS[variant]
    ai = cls(case["player"], case["N"], case["K"])
    _, cells, _, fallback = ai._prepare(case["board"], 30.)
    position = position_cls(ai, cells)
    before = digest(signature(position))
    candidates = digest(ai._ordered_moves(position, ai.player_id, 0))
    started = time.perf_counter()
    ai._deadline = started + 30.
    score, move = ai._search_root(position, depth, fallback)
    elapsed = time.perf_counter() - started
    peak = tracemalloc.get_traced_memory()[1] if traced else None
    process = memory_usage() if sample_process else None
    after = digest(signature(position))
    stack_empty = not getattr(position, "_undo_stack", [])
    if before != after or not stack_empty:
        raise AssertionError("v2 state/undo stack not restored")
    return {
        "score": score, "move": move, "search": dict(ai.stats), "elapsed_s": elapsed,
        "candidates_sha256": candidates,
        "cache_sha256": digest({"table": sorted(ai._table.items()),
                                "lines": sorted(ai._line_cache.items())}),
        "before_sha256": before, "after_sha256": after, "undo_stack_empty": stack_empty,
        "peak_undo_depth": getattr(position, "peak_undo_depth", 0),
        "peak_traced_bytes": peak, "process_at_search_end": process,
    }


def summarize_fixed(plan, rows):
    cases = {c["id"]: c for c in plan["cases"]}
    pairs = defaultdict(dict)
    for row in rows:
        pairs[row["case"], row["depth"], row["repeat"]][row["variant"]] = row
    groups = defaultdict(lambda: defaultdict(list))
    for (case_id, depth, _), pair in pairs.items():
        c = cases[case_id]
        key = c["cohort"], c["N"], c["K"], c["family"], depth
        groups[key][case_id].append(pair)
    output = []
    for key, by_case in sorted(groups.items()):
        ratios = [statistics.median(p["v2"]["elapsed_s"] / p["v1"]["elapsed_s"] for p in ps)
                  for ps in by_case.values()]
        output.append({
            "cohort": key[0], "N": key[1], "K": key[2], "family": key[3], "depth": key[4],
            "cases": len(by_case), "pairs": sum(map(len, by_case.values())),
            "mean_case_median_ms": {
                v: 1000 * statistics.mean(statistics.median(p[v]["elapsed_s"] for p in ps)
                                         for ps in by_case.values()) for v in VARIANTS},
            "geomean_paired_ratio": math.exp(statistics.mean(map(math.log, ratios))),
            "slower_case_depth_units": sum(r > 1 for r in ratios),
        })
    return output


def memory_usage():
    """Windows working set/private bytes; no Unix-only resource dependency."""
    if os.name != "nt":
        return None
    from ctypes import wintypes

    class Counters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
            (name, ctypes.c_size_t) for name in (
                "peak_working_set", "working_set", "peak_paged", "paged",
                "peak_nonpaged", "nonpaged", "pagefile", "peak_pagefile", "private_bytes",
            )]

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    psapi.GetProcessMemoryInfo.argtypes = (
        wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD,
    )
    psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
    counters = Counters()
    counters.cb = ctypes.sizeof(counters)
    if not psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(counters),
                                    counters.cb):
        raise ctypes.WinError(ctypes.get_last_error())
    return {name: getattr(counters, name) for name in (
        "working_set", "peak_working_set", "private_bytes",
    )}


def memory_worker(spec):
    memory_usage()  # Load the Windows API before tracing; same harness for both variants.
    gc.collect()
    before = memory_usage()
    traced = spec["mode"] == "traced"
    if traced:
        tracemalloc.start()
    try:
        result = fixed_search(spec["case"], spec["variant"], spec["depth"],
                              traced=traced, sample_process=True)
    finally:
        if traced:
            tracemalloc.stop()
    return {**result, "pid": os.getpid(), "process_before": before}


def judge_worker(spec):
    """Observe the stock judge's calls/results; do not change its decisions."""
    original_call, original_game = arena.call_get_move, arena.play_one_game
    calls, games = [], []

    def call(ai, board, last, budget):
        move, elapsed, error = original_call(ai, board, last, budget)
        calls.append({"player": ai.player_id, "move": move, "elapsed_s": elapsed,
                      "budget_s": budget, "error": error,
                      "legal_error": None if error else arena.validate_move(move, board)})
        return move, elapsed, error

    def game(black, white, args, number):
        start = len(calls)
        winner, reason, moves, names = original_game(black, white, args, number)
        games.append({"number": number, "winner": winner, "reason": reason, "moves": moves,
                      "names": names, "calls": calls[start:]})
        return winner, reason, moves, names

    argv = ["arena.py", spec["ai_a"], spec["ai_b"], "--board", str(spec["N"]),
            "--win", str(spec["K"]), "--games", "2", "--quiet"]
    if spec["budget_s"] is not None:
        argv += ["--time", str(spec["budget_s"])]
    output = io.StringIO()
    old_argv = sys.argv
    random.seed(spec["seed"])
    arena.call_get_move, arena.play_one_game = call, game
    sys.argv = argv
    try:
        with contextlib.redirect_stdout(output):
            arena.main()
    finally:
        arena.call_get_move, arena.play_one_game = original_call, original_game
        sys.argv = old_argv
    return {"argv": argv, "stdout": output.getvalue(), "games": games}


def run_process(argv, cwd, *, data=None, timeout=300):
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONDONTWRITEBYTECODE": "1"}
    env.pop("PYTHONPATH", None)
    started = time.perf_counter()
    try:
        completed = subprocess.run(
            [sys.executable, "-B", "-S", *argv], cwd=cwd, input=data, text=True,
            encoding="utf-8", capture_output=True, timeout=timeout, env=env,
        )
    except subprocess.TimeoutExpired as exc:
        def text(value):
            return value.decode("utf-8", errors="replace") if isinstance(value, bytes) else value or ""

        return {"returncode": 124, "elapsed_s": time.perf_counter() - started,
                "stdout": text(exc.stdout), "stderr": text(exc.stderr) + f"\nworker timeout {timeout}s"}
    return {"returncode": completed.returncode, "elapsed_s": time.perf_counter() - started,
            "stdout": completed.stdout, "stderr": completed.stderr}


def require_success(result):
    if result["returncode"]:
        raise RuntimeError(f"subprocess failed: {result['stderr'][-1000:]}")


def build_plan(seed):
    # White-list tracked Python/evidence, plus the explicit research directory.
    tracked = subprocess.check_output(
        ["git", "ls-files", "--", "assignment1"], cwd=ROOT.parent, text=True,
    ).splitlines()
    paths = {p.removeprefix("assignment1/") for p in tracked
             if p.endswith(".py") or (p.startswith("assignment1/results/") and p.endswith(".json"))}
    paths.add("gomoku_ai_v2.py")
    paths.update(str(p.relative_to(ROOT)).replace("\\", "/")
                 for p in (ROOT / "research").glob("*.py"))
    for directory in ("results", "results_balanced", "results_extension"):
        paths.update(str(p.relative_to(ROOT)).replace("\\", "/")
                     for p in (ROOT / "research" / directory).glob("*.json"))
    previous = json.loads((ROOT / "research/results_extension/plan.json").read_text(encoding="utf-8"))
    cases = [{**c, "source_id": c["id"], "id": "repeat/" + c["id"], "cohort": "integration_repeat"}
             for c in previous["cases"] if c["cohort"] == "validation"]
    for n, k in ((5, 3), (5, 5), (8, 6), (9, 9), (15, 3), (15, 6), (15, 10), (15, 15)):
        board = [[0] * n for _ in range(n)]
        board[n // 2][n // 2], board[0][0] = 1, 2
        cases.append({"id": f"boundary/{n}/{k}", "N": n, "K": k, "player": 1,
                      "board": board, "opening": [[n // 2, n // 2], [0, 0]],
                      "family": "center_two", "cohort": "boundary"})
    first_ids = {}
    for c in cases:
        first_ids.setdefault((c["cohort"], c["N"], c["K"], c["family"]), c["id"])
    judge_specs = [
        {"id": f"default/{n}/{k}", "N": n, "K": k, "budget_s": None,
         "ai_a": "gomoku_ai_v2.py", "ai_b": "random_ai.py", "seed": seed + n}
        for n, k in ((9, 4), (15, 5))
    ] + [
        {"id": f"short/{n}/{k}", "N": n, "K": k, "budget_s": .05,
         "ai_a": "gomoku_ai_v2.py", "ai_b": "random_ai.py", "seed": seed + n + k}
        for n, k in ((5, 3), (9, 4), (15, 5), (15, 15))
    ] + [
        {"id": f"versus_v1/{n}/{k}", "N": n, "K": k, "budget_s": .1,
         "ai_a": "gomoku_ai_v2.py", "ai_b": "gomoku_ai.py", "seed": seed + n}
        for n, k in ((9, 4), (15, 5))
    ]
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(), "seed": seed,
        "python": sys.version, "platform": platform.platform(),
        "head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "v1_tag_commit": subprocess.check_output(
            ["git", "rev-parse", "assignment-one^{}"], cwd=ROOT, text=True).strip(),
        "clean_file_sha256": {p: file_hash(ROOT / p) for p in sorted(paths)},
        "cases": cases, "depths": [2, 3], "fixed_repeats": 3,
        "memory_cases": sorted(first_ids.values()), "memory_depth": 3,
        "memory_repeats": 3, "memory_modes": ["traced", "process"], "judge_specs": judge_specs,
        "notes": "Integration repeat of 64 third-round validation roots, not a new holdout; "
                 "8 preselected boundary roots. Fresh AI/caches per fixed search, shuffled paired "
                 "order, 30s tree deadline, construction/prepass/validation excluded from timing. "
                 "No tracing/profiling during speed runs. Every memory record is a new -B -S "
                 "process, traced and untraced modes separate. Trace peak includes construction "
                 "and initial check, excludes post-search serialization. Windows process data "
                 "includes the common harness and interpreter, not an AI-only footprint. "
                 "All failures retained; no release or manual verification is implied.",
    }


def acceptance(plan, clean, out):
    result = {"clean_manifest_matches": all(file_hash(clean / p) == h
              for p, h in plan["clean_file_sha256"].items()), "checks": []}
    write_json(out / "acceptance.json", result)
    tests = run_process(["-m", "unittest", "-v", *TESTS], clean)
    (out / "unit_tests.txt").write_text(tests["stdout"] + tests["stderr"], encoding="utf-8")
    match = re.search(r"Ran (\d+) tests in ([\d.]+)s", tests["stderr"])
    result["unit_tests"] = {"returncode": tests["returncode"], "log": "unit_tests.txt",
                            "tests": int(match[1]) if match else None,
                            "elapsed_s": float(match[2]) if match else None}
    write_json(out / "acceptance.json", result)
    require_success(tests)
    # Only one candidate file exists in this directory; -I also excludes site/PYTHONPATH.
    with tempfile.TemporaryDirectory(prefix="gomoku-v2-only-") as directory:
        alone = Path(directory)
        shutil.copyfile(clean / "gomoku_ai_v2.py", alone / "gomoku_ai_v2.py")
        code = (
            "import importlib.util,sys,copy,json; "
            "s=importlib.util.spec_from_file_location('isolated',sys.argv[1]);"
            "m=importlib.util.module_from_spec(s);s.loader.exec_module(m);"
            "b=[[0]*15 for _ in range(15)];b[7][7]=1;b[0][0]=2;"
            "before=copy.deepcopy(b);a=m.GomokuAI(1,15,5);v=a.get_move(b,(0,0),.1);"
            "assert type(v) is tuple and len(v)==2 and all(type(i) is int for i in v);"
            "assert 0<=v[0]<15 and 0<=v[1]<15 and b[v[0]][v[1]]==0 and b==before;"
            "print(json.dumps({'name':m.NAME,'move':v,'only_file':True}))"
        )
        isolated = run_process(["-I", "-c", code, str(alone / "gomoku_ai_v2.py")], alone)
        result["checks"].append({"name": "isolated_candidate", **isolated})
        write_json(out / "acceptance.json", result)
        require_success(isolated)
    for color in ("black", "white"):
        record = clean / f"cli_v2_{color}.json"
        args = ["main.py", "--mode", "ava", "--board", "5", "--win", "3", "--time", ".05",
                "--ai-black", "gomoku_ai_v2.py" if color == "black" else "random_ai.py",
                "--ai-white", "gomoku_ai_v2.py" if color == "white" else "random_ai.py",
                "--quiet", "--save-record", str(record)]
        run = run_process(args, clean)
        row = {"name": f"CLI_external_{color}", "argv": args, **run}
        if record.exists():
            row["record"] = json.loads(record.read_text(encoding="utf-8"))
        result["checks"].append(row)
        write_json(out / "acceptance.json", result)
        require_success(run)
        if "record" not in row or "WindowSearchV2" not in run["stdout"]:
            raise AssertionError("CLI candidate/name/record acceptance failed")
    audits = [
        ("v1", ["verify_results.py", "--output", str(out / "v1_verification.json")], None),
        ("pilot", ["-m", "research.verify_forks"], "results"),
        ("balanced", ["-m", "research.verify_balanced_forks"], "results_balanced"),
        ("extension", ["-m", "research.verify_snapshot_undo"], "results_extension"),
    ]
    for name, argv, directory in audits:
        audit = run_process(argv, clean, timeout=600)
        (out / f"{name}_audit.txt").write_text(audit["stdout"] + audit["stderr"], encoding="utf-8")
        result["checks"].append({"name": f"{name}_audit", "returncode": audit["returncode"],
                                 "elapsed_s": audit["elapsed_s"], "log": f"{name}_audit.txt"})
        write_json(out / "acceptance.json", result)
        require_success(audit)
        if directory:
            shutil.copyfile(clean / "research" / directory / "verification.json",
                            out / f"{name}_verification.json")
    games = []
    for spec in plan["judge_specs"]:
        run = run_process(["-m", "research.study_v2", "--judge-worker"], clean,
                          data=json.dumps(spec), timeout=600)
        row = {"id": spec["id"], "returncode": run["returncode"], "elapsed_s": run["elapsed_s"],
               "stderr": run["stderr"]}
        if run["returncode"] == 0:
            row.update(json.loads(run["stdout"]))
        else:
            row["stdout"] = run["stdout"]
        games.append(row)
        write_json(out / "judge.json", {"plan_sha256": digest(plan), "complete": False,
                                       "records": games})
        require_success(run)
        if any(c["error"] or c["legal_error"] or c["elapsed_s"] > c["budget_s"]
               for g in row["games"] for c in g["calls"]):
            raise AssertionError("stock judge failure retained")
        print(f"Judge accepted {spec['id']}", flush=True)
    write_json(out / "judge.json", {"plan_sha256": digest(plan), "complete": True, "records": games})
    result["complete"] = True
    write_json(out / "acceptance.json", result)


def fixed_study(plan, out):
    fixed = []
    blocks = [(c, d, r) for c in plan["cases"] for d in plan["depths"]
              for r in range(plan["fixed_repeats"])]
    rng = random.Random(plan["seed"])
    rng.shuffle(blocks)
    for case, depth, repeat in blocks:
        order = list(VARIANTS)
        rng.shuffle(order)
        pair = []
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
            pair.append(row)
        write_json(out / "fixed_depth.json", {"plan_sha256": digest(plan), "complete": False,
                                             "records": fixed})
        if tree_signature(pair[0]) != tree_signature(pair[1]):
            raise AssertionError("standalone candidate equal-tree mismatch retained")
        if len(fixed) % 144 == 0:
            print(f"Fixed accepted {len(fixed)}/{len(blocks) * 2}", flush=True)
    write_json(out / "fixed_depth.json", {"plan_sha256": digest(plan), "complete": True,
                                         "records": fixed, "summary": summarize_fixed(plan, fixed)})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "research/results_v2")
    workers = parser.add_mutually_exclusive_group()
    workers.add_argument("--memory-worker", action="store_true")
    workers.add_argument("--judge-worker", action="store_true")
    workers.add_argument("--fixed-worker", action="store_true")
    args = parser.parse_args(argv)
    if args.memory_worker or args.judge_worker or args.fixed_worker:
        spec = json.load(sys.stdin)
        if args.fixed_worker:
            fixed_study(spec["plan"], Path(spec["output_dir"]))
            return 0
        result = memory_worker(spec) if args.memory_worker else judge_worker(spec)
        print(json.dumps(result))
        return 0
    out = args.output_dir.resolve()
    if out.exists():
        parser.error("evidence directory already exists; choose a new output directory")
    plan = build_plan(9302026)
    write_json(out / "plan.json", plan)
    if (ROOT / "assignment-1-code.zip").is_file():
        with zipfile.ZipFile(ROOT / "assignment-1-code.zip") as archive:
            course = {p: archive.read(p) == (ROOT / p).read_bytes()
                      for p in ("arena.py", "random_ai.py")}
        write_json(out / "course_files.json", course)
        if not all(course.values()):
            raise AssertionError("stock course files have changed")
    with tempfile.TemporaryDirectory(prefix="gomoku-v2-clean-") as directory:
        clean = Path(directory) / "assignment1"
        for name in plan["clean_file_sha256"]:
            target = clean / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, target)
        acceptance(plan, clean, out)
        # Speed, then memory: no concurrent workloads and no instrumented speed tests.
        run = run_process(["-m", "research.study_v2", "--fixed-worker"], clean,
                          data=json.dumps({"plan": plan, "output_dir": str(out)}), timeout=600)
        (out / "fixed_run.txt").write_text(run["stdout"] + run["stderr"], encoding="utf-8")
        require_success(run)
        rng = random.Random(plan["seed"])
        print("Fixed-depth repeated timing accepted.", flush=True)
        memory = []
        by_id = {c["id"]: c for c in plan["cases"]}
        for case_id in plan["memory_cases"]:
            for mode in plan["memory_modes"]:
                for repeat in range(plan["memory_repeats"]):
                    order = list(VARIANTS)
                    rng.shuffle(order)
                    for index, variant in enumerate(order):
                        spec = {"case": by_id[case_id], "variant": variant,
                                "depth": plan["memory_depth"], "mode": mode}
                        run = run_process(["-m", "research.study_v2", "--memory-worker"], clean,
                                          data=json.dumps(spec))
                        row = {"case": case_id, "variant": variant, "mode": mode,
                               "repeat": repeat, "order": index, "returncode": run["returncode"]}
                        if run["returncode"] == 0:
                            row.update(json.loads(run["stdout"]))
                        else:
                            row.update(stdout=run["stdout"], stderr=run["stderr"])
                        memory.append(row)
                        write_json(out / "memory.json", {"plan_sha256": digest(plan),
                                                       "complete": False, "records": memory})
                        require_success(run)
            print(f"Memory accepted {case_id}", flush=True)
        write_json(out / "memory.json", {"plan_sha256": digest(plan), "complete": True,
                                        "records": memory})
    print(f"Candidate evidence saved to {out}; manual review/release still pending.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
