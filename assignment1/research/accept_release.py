"""Sequential official-v2 acceptance inside an exported Git-index checkout."""

import argparse
import copy
import hashlib
import json
import math
import platform
import shutil
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from gomoku_game import GomokuGame
from records import load_record
from research.study_v2 import run_process, require_success, judge_worker
from research.verify_release import verify_records

ROOT = Path(__file__).resolve().parents[1]


def gui_worker():
    import inspect
    import tkinter as tk
    from gui import GomokuApp

    games = []
    for human in ("black", "white"):
        root = tk.Tk()
        root.withdraw()
        tk_patchlevel = root.tk.call("info", "patchlevel")
        app = None
        try:
            args = SimpleNamespace(mode="hva", human=human, board=5, win=3, time=.05,
                                   ai_black=ROOT / "gomoku_ai.py", ai_white=ROOT / "gomoku_ai.py")
            app = GomokuApp(root, args)
            ai_color = 2 if human == "black" else 1
            ai, label = app.players[ai_color]
            assert Path(inspect.getfile(ai.__class__)).resolve() == ROOT / "gomoku_ai.py"
            assert "v2 快照版" in label
            assert app.profile[ai_color].get() == "Alpha-Beta（v2 快照版）"
            deadline = time.perf_counter() + 30
            while not app.game.finished and time.perf_counter() < deadline:
                root.update()
                if not app.pending and app.players[app.game.current_player][0] is None:
                    r, c = next((r, c) for r in range(5) for c in range(5)
                                if app.game.board[r][c] == 0)
                    x, y, step = app._metrics()
                    app._on_click(SimpleNamespace(x=x + c * step, y=y + r * step))
                time.sleep(.005)
            assert app.game.finished and app._forfeit_reason is None
            board, winner, count = copy.deepcopy(app.game.board), app.game.winner, len(app.moves)
            with tempfile.TemporaryDirectory(prefix="gomoku-release-record-") as directory:
                path = Path(directory) / "正式 v2 棋谱.json"
                with patch("gui.filedialog.asksaveasfilename", return_value=str(path)):
                    app.save()
                record = load_record(path)
                assert len(record["moves"]) == count
                with patch("gui.filedialog.askopenfilename", return_value=str(path)):
                    app.open()
                app.step_replay(0)
                assert app.game.move_count == 0
                app.step_replay(count)
                assert app.game.board == board and app.game.winner == winner
            games.append({"human": human, "ai_path": "gomoku_ai.py", "label": label,
                          "moves": count, "winner": winner, "save_import_replay": True})
        finally:
            if app:
                app.close()
            else:
                root.destroy()
    return {"tk_patchlevel": tk_patchlevel, "games": games}


def acceptance(out):
    if out.exists():
        raise ValueError("preserve previous acceptance attempts; choose a fresh directory")
    out.mkdir(parents=True)
    plan = json.loads((ROOT / "research/release_results/plan.json").read_text(encoding="utf-8"))
    state = {"decision_date": plan["decision_date"], "python": sys.version,
             "platform": platform.platform(), "complete": False, "checks": []}

    def save():
        (out / "acceptance.json").write_text(
            json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    def run(name, argv, *, data=None, cwd=ROOT, timeout=600):
        result = run_process(argv, cwd, data=data, timeout=timeout)
        log = name + ".txt"
        (out / log).write_text(result["stdout"] + result["stderr"], encoding="utf-8")
        row = {"name": name, "argv": argv, "returncode": result["returncode"],
               "elapsed_s": result["elapsed_s"], "log": log}
        state["checks"].append(row)
        save()
        require_success(result)
        return row, result

    manifest = json.loads((ROOT / "research/release_results/export_manifest.json").read_text(
        encoding="utf-8"))
    assert all(hashlib.sha256((ROOT.parent / p).read_bytes()).hexdigest() == h
               for p, h in manifest["file_sha256"].items())
    assert not any(ROOT.rglob("__pycache__"))
    assert not any(p.suffix in (".zip", ".pdf") for p in ROOT.rglob("*") if p.is_file())
    assert not (ROOT.parent / "ai_baseline.py").exists()
    assert (ROOT / "gomoku_ai.py").read_bytes() == (ROOT / "gomoku_ai_v2.py").read_bytes()
    state["export"] = {"source": "Git index via git checkout-index",
                       "files": len(manifest["file_sha256"]), "all_bytes_match": True,
                       "no_course_attachments_cache_or_local_ai": True,
                       "official_equals_frozen_candidate": True}
    save()
    code = (
        "import json,sys,unittest;"
        "suite=unittest.defaultTestLoader.loadTestsFromNames(json.loads(sys.argv[1]));"
        "r=unittest.TextTestRunner(verbosity=2).run(suite);"
        "print(json.dumps({'tests':r.testsRun,'failures':len(r.failures),"
        "'errors':len(r.errors),'skipped':len(r.skipped),"
        "'expected_failures':len(r.expectedFailures),"
        "'unexpected_successes':len(r.unexpectedSuccesses)}));"
        "sys.exit(not r.wasSuccessful())"
    )
    row, result = run("unit_tests", ["-c", code, json.dumps(plan["test_modules"])])
    row["result"] = json.loads(result["stdout"])
    assert row["result"]["tests"] == plan["expected_tests"]
    assert all(v == 0 for k, v in row["result"].items() if k != "tests")
    save()

    with tempfile.TemporaryDirectory(prefix="gomoku-official-only-") as directory:
        alone = Path(directory)
        shutil.copyfile(ROOT / "gomoku_ai.py", alone / "gomoku_ai.py")
        code = (
            "import importlib.util,sys,copy,json;"
            "s=importlib.util.spec_from_file_location('official',sys.argv[1]);"
            "m=importlib.util.module_from_spec(s);s.loader.exec_module(m);"
            "b=[[0]*15 for _ in range(15)];b[7][7]=1;b[0][0]=2;"
            "before=copy.deepcopy(b);a=m.GomokuAI(1,15,5);v=a.get_move(b,(0,0),.1);"
            "assert type(v) is tuple and len(v)==2 and all(type(i) is int for i in v);"
            "assert 0<=v[0]<15 and 0<=v[1]<15 and b[v[0]][v[1]]==0 and b==before;"
            "assert m.NAME=='WindowSearchV2';"
            "print(json.dumps({'name':m.NAME,'move':v,'board_unchanged':True}))"
        )
        run("isolated_official", ["-I", "-c", code, str(alone / "gomoku_ai.py")], cwd=alone)

    grid_input = "".join(f"{r} {c}\n" for r in range(5) for c in range(5))
    cases = [
        ("cli_hvh", ["--mode", "hvh"], "oops\n-1 0\n0 0\n0 0\n1 0\n0 1\n1 1\n0 2\n"),
        ("cli_human_black", ["--mode", "hva", "--human", "black"], grid_input),
        ("cli_human_white", ["--mode", "hva", "--human", "white"], grid_input),
        ("cli_self", ["--mode", "ava", "--quiet"], None),
        ("cli_external", ["--mode", "ava", "--ai-black", "gomoku_ai.py",
                          "--ai-white", "random_ai.py"], None),
    ]
    for name, extra, data in cases:
        path = out / (name + ".json")
        row, result = run(name, ["main.py", "--board", "5", "--win", "3", "--time", ".05",
                                 "--save-record", str(path), *extra], data=data)
        record = load_record(path)
        game = GomokuGame(record["board_size"], record["win_length"])
        for move in record["moves"]:
            game.play(tuple(move))
        assert game.finished
        if name in ("cli_human_black", "cli_human_white", "cli_external"):
            assert "WindowSearchV2" in result["stdout"]
        row["record"] = {"file": path.name, "moves": game.move_count,
                         "winner": game.winner, "legal_terminal_replay": True}
        save()
    row, result = run("gui_official_both_colors", ["-m", "research.accept_release", "--gui-worker"])
    row["result"] = json.loads(result["stdout"])
    save()

    specs = [(9, 4, None), (15, 5, None), (5, 3, .05), (15, 15, .05)]
    judge_games, judge_calls = 0, 0
    for n, k, budget in specs:
        spec = {"N": n, "K": k, "budget_s": budget, "seed": plan["seed"] + n,
                "ai_a": "gomoku_ai.py", "ai_b": "random_ai.py"}
        row, result = run(f"judge_{n}_{k}_{budget}",
                          ["-m", "research.accept_release", "--judge-worker"],
                          data=json.dumps(spec))
        row["result"] = saved = json.loads(result["stdout"])
        assert ("--time" in saved["argv"]) == (budget is not None)
        assert len(saved["games"]) == 2
        for record in saved["games"]:
            game = GomokuGame(n, k)
            for call in record["calls"]:
                assert call["error"] is None and call["legal_error"] is None
                assert math.isfinite(call["elapsed_s"]) and 0 <= call["elapsed_s"] <= (budget or 5)
                assert call["budget_s"] == (budget or 5) and call["player"] == game.current_player
                game.play(tuple(call["move"]))
                judge_calls += 1
            assert game.finished and game.winner == record["winner"]
            assert len(record["calls"]) == record["moves"]
            assert record["reason"] == ("board full" if game.winner == 0 else f"{k}-in-a-row")
            judge_games += 1
        save()
    state["judge"] = {"games": judge_games, "timed_calls": judge_calls,
                      "default_5s_games": 4, "short_boundary_games": 4, "protocol_failures": 0}

    archive = ROOT / "research/v1_archive"
    code = (
        "import json,hashlib;from pathlib import Path;"
        "p=json.loads(Path('research/results_v2/plan.json').read_text(encoding='utf-8'));"
        "assert all(hashlib.sha256(Path(n).read_bytes()).hexdigest()==h "
        "for n,h in p['clean_file_sha256'].items());"
        "print(json.dumps({'bound_files':len(p['clean_file_sha256']),'all_match':True}))"
    )
    row, result = run("archive_manifest", ["-c", code], cwd=archive)
    row["result"] = json.loads(result["stdout"])
    run("archive_v1", ["verify_results.py", "--output", str(out / "v1_verification.json")],
        cwd=archive)
    code = (
        "import json;from pathlib import Path;from research.verify_v2 import verify;"
        "print(json.dumps(verify(Path('research/results_v2')),ensure_ascii=False))"
    )
    row, result = run("archive_v2_reexecution", ["-c", code], cwd=archive)
    row["result"] = json.loads(result["stdout"])
    save()
    data = json.loads((ROOT / "research/release_results/benchmark_v2.json").read_text(encoding="utf-8"))
    state["v2_experiments"] = verify_records(plan, data)
    rejected = []
    for field in ("winner", "outcome_a", "elapsed_s", "summary", "coverage"):
        changed = copy.deepcopy(data)
        if field == "winner":
            changed["games"][0]["winner"] = 0
        elif field == "outcome_a":
            changed["games"][0]["outcome_a"] = "loss"
        elif field == "elapsed_s":
            changed["games"][0]["moves"][0]["elapsed_s"] = plan["budget_s"] + 1
        elif field == "summary":
            changed["summary"][0]["wins"] += 1
        else:
            changed["games"].pop()
        try:
            verify_records(plan, changed)
        except ValueError:
            rejected.append(field)
        else:
            raise AssertionError(f"mutated {field} was accepted")
    state["audit_mutations_rejected"] = rejected
    state["complete"] = True
    save()
    print(json.dumps({"complete": True, "checks": len(state["checks"]),
                      "unit_tests": plan["expected_tests"], "judge_games": judge_games,
                      "experiment_games": state["v2_experiments"]["replayed_games"]}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    workers = parser.add_mutually_exclusive_group()
    workers.add_argument("--gui-worker", action="store_true")
    workers.add_argument("--judge-worker", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.gui_worker or args.judge_worker:
        result = gui_worker() if args.gui_worker else judge_worker(json.load(sys.stdin))
        print(json.dumps(result, ensure_ascii=False))
    elif args.output:
        acceptance(args.output.resolve())
    else:
        parser.error("--output must be a new acceptance directory")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
