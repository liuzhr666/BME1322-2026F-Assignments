"""Reproduce six known shared-layer limits; success means confirmed, not fixed."""

import argparse
import contextlib
import hashlib
import inspect
import io
import json
import os
import platform
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import arena
import main as cli
from gomoku_game import GomokuGame

ROOT = Path(__file__).resolve().parents[1]


def call_cli(argv, cwd=ROOT, *, data=None):
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONDONTWRITEBYTECODE": "1"}
    env.pop("PYTHONPATH", None)
    result = subprocess.run([sys.executable, "-B", "-S", *argv], cwd=cwd, input=data,
                            encoding="utf-8", text=True, capture_output=True,
                            timeout=10, env=env)
    return {"argv": argv, "returncode": result.returncode,
            "stdout": result.stdout, "stderr": result.stderr}


def over_budget_completed_call():
    class CompletedAfterJoin:
        def __init__(self, *, target, daemon):
            self.target = target

        def start(self):
            pass

        def join(self, timeout):
            self.target()

        def is_alive(self):
            return False

    ai = SimpleNamespace(get_move=lambda *args: (0, 0))
    # Force the post-join observation: a completed worker and an over-budget clock.
    # This is a branch/interleaving reproduction, not a measured occurrence rate.
    with patch.object(arena.threading, "Thread", CompletedAfterJoin), \
            patch.object(arena.time, "perf_counter", side_effect=[0., .11]):
        move, elapsed, error = arena.call_get_move(ai, [[0] * 3 for _ in range(3)], None, .1)
    assert move == (0, 0) and elapsed > .1 and error is None
    output = io.StringIO()
    moves = ((0, 0), (1, 0), (0, 1), (1, 1), (0, 2))
    with patch.object(cli, "load_ai", return_value=(lambda *args: object(), "BoundaryFixture")), \
            patch.object(cli, "call_get_move", side_effect=[(m, .11, None) for m in moves]), \
            contextlib.redirect_stdout(output):
        code = cli.main(["--mode", "ava", "--board", "3", "--win", "3",
                         "--time", ".1", "--quiet"])
    assert code == 0 and "Winner: Black X" in output.getvalue()
    return {"method": "Controlled completed-thread/clock interleaving; CLI uses injected judge verdicts.",
            "budget_s": .1, "elapsed_s": elapsed, "move": move, "error": error,
            "cli_accepts_completed_over_budget_verdict": True,
            "not_proved": "Frequency in real runs, or AI-only computation time versus scheduling tail."}


class BlockingFixture:
    def __init__(self):
        self.entered = threading.Event()
        self.release = threading.Event()
        self.thread = None

    def get_move(self, *args):
        self.thread = threading.current_thread()
        self.entered.set()
        if not self.release.wait(5):
            raise RuntimeError("bounded fixture cleanup deadline")
        return (0, 0)


def surviving_timeout_workers():
    import tkinter as tk
    from gui import GomokuApp

    targets = []
    app = root = None
    try:
        direct = BlockingFixture()
        targets.append(direct)
        move, elapsed, error = arena.call_get_move(direct, [[0] * 5 for _ in range(5)], None, .01)
        assert direct.entered.wait(1) and move is None and error == "timeout"
        assert direct.thread.is_alive() and direct.thread.daemon
        direct_alive = direct.thread.is_alive()

        root = tk.Tk()
        root.withdraw()
        args = SimpleNamespace(mode="hvh", human="black", board=5, win=3, time=.01,
                               ai_black=ROOT / "gomoku_ai.py", ai_white=ROOT / "gomoku_ai.py")
        app = GomokuApp(root, args)
        gui_targets = []
        for _ in range(2):
            target = BlockingFixture()
            targets.append(target)
            gui_targets.append(target)
            app.players[1] = (target, "BlockingFixture")
            generation = app._generation
            app._start_ai(generation)
            assert target.entered.wait(1)
            verdict = app._results.get(timeout=1)
            assert verdict[0] == generation and verdict[4] == "timeout"
            app.new_game()
            app._results.put(verdict)
            app._poll_results()
            assert app.game.move_count == 0 and app._forfeit_reason is None
            assert target.thread.is_alive()
        alive = sum(t.thread.is_alive() for t in gui_targets)
        assert alive == 2
        result = {"method": "Real watchdog threads and hidden Tk restart/poll paths with bounded event fixtures.",
                  "budget_s": .01, "direct_elapsed_s": elapsed, "direct_error": error,
                  "daemon_ai_alive_after_timeout": direct_alive,
                  "gui_restarts": 2, "abandoned_ai_threads_still_alive": alive,
                  "stale_results_ignored": True, "tk_patchlevel": root.tk.call("info", "patchlevel")}
    finally:
        for target in targets:
            target.release.set()
        for target in targets:
            if target.thread:
                target.thread.join(2)
                assert not target.thread.is_alive()
        if app:
            app.close()
        elif root:
            root.destroy()
    result["all_fixture_ai_threads_released_and_joined"] = True
    return result


def nonfinite_judge_budget(directory):
    slow = directory / "slow.py"
    slow.write_text(
        "import time\nclass GomokuAI:\n"
        "    def __init__(self, *args): pass\n"
        "    def get_move(self, *args):\n"
        "        time.sleep(.5)\n        return (0, 0)\n", encoding="utf-8")
    runs = []
    for value in ("nan", "inf"):
        judge = call_cli(["arena.py", str(slow), str(slow), "--board", "5", "--win", "3",
                          "--time", value, "--games", "1", "--quiet"])
        own = call_cli(["main.py", "--mode", "hvh", "--board", "5", "--win", "3",
                       "--time", value])
        assert judge["returncode"] != 0 and "Traceback" in judge["stderr"]
        assert own["returncode"] == 2 and "positive and finite" in own["stderr"]
        runs.append({"time_argument": value, "course_judge": judge, "own_cli": own})
    return {"method": "Real isolated CLI subprocesses, not mocked argparse.", "runs": runs,
            "own_gui_also_checks_math_isfinite": "gui.GomokuApp.new_game source",
            "scope": "Non-finite validation is missing in the course judge, not in own CLI/GUI."}


def duplicate_display_names(directory):
    source = (
        "class GomokuAI:\n"
        "    def __init__(self, *args): pass\n"
        "    def get_move(self, board, *args):\n"
        "        return next((r, c) for r, row in enumerate(board)\n"
        "                    for c, v in enumerate(row) if v == 0)\n"
    )
    paths = [directory / "unnamed_a.py", directory / "unnamed_b.py"]
    for path in paths:
        path.write_text(source, encoding="utf-8")
    names = [arena.load_ai(path)[1] for path in paths]
    assert names[0] == names[1]
    output = io.StringIO()
    args = SimpleNamespace(ai_a=str(paths[0]), ai_b=str(paths[1]),
                           board=5, win=3, time=.1, games=2, quiet=True)
    with contextlib.redirect_stdout(output):
        arena.play_match(args)
    score = next(line for line in output.getvalue().splitlines() if line.startswith("Match score:"))
    assert score == f"Match score: {names[0]} 2.0 : 2.0 {names[1]}"
    return {"method": "Two actual AI files without NAME, actual two-game match.",
            "same_directory": True, "loaded_names": names, "reported_score": score,
            "score_keys_if_constructed_as_in_judge": len({name: 0. for name in names}),
            "games": 2, "stdout": output.getvalue(),
            "experiment_workaround": "Saved benchmark roles and a_color, not this display-name score."}


def list_move_disagreement(directory):
    import tkinter as tk
    from gui import GomokuApp
    from gomoku_ai import GomokuAI

    path = directory / "list_move.py"
    path.write_text(
        "class GomokuAI:\n    def __init__(self, *args): pass\n"
        "    def get_move(self, *args): return [0, 0]\n", encoding="utf-8")
    judge_error = arena.validate_move([0, 0], [[0] * 5 for _ in range(5)])
    assert judge_error is None
    try:
        GomokuGame(5, 3).validate_move([0, 0])
    except ValueError as exc:
        game_error = str(exc)
    else:
        raise AssertionError("GomokuGame unexpectedly accepted the list")
    run = call_cli(["main.py", "--mode", "ava", "--board", "5", "--win", "3",
                    "--time", ".1", "--ai-black", str(path), "--quiet"])
    assert run["returncode"] == 1 and "tuple" in run["stdout"]
    root = tk.Tk()
    root.withdraw()
    app = None
    try:
        args = SimpleNamespace(mode="hva", human="white", board=5, win=3, time=.1,
                               ai_black=path, ai_white=ROOT / "gomoku_ai.py")
        app = GomokuApp(root, args)
        app._start_ai(app._generation)
        deadline = time.perf_counter() + 2
        while not app.game.finished and time.perf_counter() < deadline:
            root.update()
            time.sleep(.005)
        assert app.game.winner == 2 and "tuple" in app._forfeit_reason
        gui_error = app._forfeit_reason
    finally:
        if app:
            app.close()
        else:
            root.destroy()
    official = GomokuAI(1, 5, 3).get_move([[0] * 5 for _ in range(5)], None, .1)
    assert type(official) is tuple and all(type(v) is int for v in official)
    return {"method": "Actual list-returning external AI, CLI, hidden Tk and rule validator.",
            "course_judge_error": judge_error, "own_game_error": game_error,
            "own_cli": run, "own_gui_error": gui_error, "official_returns_tuple": True,
            "scope": "The interface is inconsistent; official v2 meets the stricter tuple contract."}


def final_save_overrides_result(directory):
    data = "0 0\n1 0\n0 1\n1 1\n0 2\n"
    args = ["main.py", "--mode", "hvh", "--board", "5", "--win", "3", "--save-record"]
    good = call_cli([*args, str(directory / "completed.json")], data=data)
    bad = call_cli([*args, str(directory / "missing_parent" / "completed.json")], data=data)
    assert good["returncode"] == 0 and bad["returncode"] == 1
    assert "Winner: Black X" in good["stdout"] and "Winner: Black X" in bad["stdout"]
    assert "Cannot run the game:" in bad["stdout"] and not bad["stderr"]
    return {"method": "Real CLI subprocesses, same finished game; actual missing-parent file error.",
            "normal_save": good, "failed_save": bad,
            "game_completed_in_both_runs": True, "save_error_changes_exit_code": True,
            "scope": "Automatic --save-record in finally, not the already-guarded interactive save command."}


def check(output):
    if output.exists():
        raise ValueError("preserve old evidence; choose a fresh output filename")
    output.parent.mkdir(parents=True, exist_ok=True)
    protected = (
        "gomoku_ai.py", "gomoku_ai_v2.py", "gomoku_ai_large_k.py",
        "arena.py", "random_ai.py", "main.py", "gui.py", "gomoku_game.py",
    )
    digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    before = {name: digest(ROOT / name) for name in protected}
    # A Git-index export intentionally has no .git directory.
    has_git = (ROOT.parent / ".git").exists()
    old_tag = (subprocess.check_output(
        ["git", "rev-parse", "assignment-one^{}"], cwd=ROOT.parent, text=True).strip()
        if has_git else None)
    state = {"review_date": "2026-10-05", "python": sys.version, "platform": platform.platform(),
             "complete": False, "findings": [], "production_file_sha256": before,
             "scope": "Known-limit reproductions. A successful probe confirms a bug/limit; it is not a fix or additional passing compliance test."}

    def save():
        output.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    save()
    with tempfile.TemporaryDirectory(prefix="gomoku-shared-boundaries-") as directory:
        directory = Path(directory)
        probes = [
            ("watchdog_completed_over_budget", over_budget_completed_call),
            ("timeout_threads_survive_restart", surviving_timeout_workers),
            ("judge_accepts_nonfinite_time_arguments", lambda: nonfinite_judge_budget(directory)),
            ("judge_merges_duplicate_names", lambda: duplicate_display_names(directory)),
            ("list_tuple_contract_disagrees", lambda: list_move_disagreement(directory)),
            ("automatic_save_overrides_exit", lambda: final_save_overrides_result(directory)),
        ]
        for name, probe in probes:
            observed = probe()
            state["findings"].append({"id": name, "confirmed": True,
                                      "fixed": False, "observed": observed})
            save()
            print(f"CONFIRMED_NOT_FIXED {name}", flush=True)
    assert before == {name: digest(ROOT / name) for name in protected}
    if has_git:
        assert old_tag == subprocess.check_output(
            ["git", "rev-parse", "assignment-one^{}"], cwd=ROOT.parent, text=True).strip()
    state.update(complete=True, confirmed_known_issues=len(state["findings"]),
                 production_sources_unchanged=True, old_tag_commit=old_tag,
                 old_tag_unchanged=True if has_git else None,
                 git_check_scope=("live repository tag verified" if has_git else
                                  "no .git in export; check the originating repository separately"),
                 no_commit_tag_or_push_performed=True)
    state["source_locations"] = {
        "arena.call_get_move": inspect.getsourcelines(arena.call_get_move)[1],
        "arena.validate_move": inspect.getsourcelines(arena.validate_move)[1],
        "arena.play_match": inspect.getsourcelines(arena.play_match)[1],
        "arena.main": inspect.getsourcelines(arena.main)[1],
        "main.play": inspect.getsourcelines(cli.play)[1],
    }
    save()
    print(json.dumps({"complete": True, "confirmed_known_issues": len(state["findings"]),
                      "production_sources_unchanged": True, "output": str(output)}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    check(args.output.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
