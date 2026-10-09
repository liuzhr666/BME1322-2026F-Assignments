"""Audit saved experiments: exact source versions, legal replays, and timing.

Optionally compare the judge and random player with the original course ZIP.
No games are rerun and no third-party packages are required.
"""

import argparse
import hashlib
import json
import statistics
import zipfile
from pathlib import Path

from benchmark import summarize
from benchmark_quality import pair_intervals
from gomoku_ai import GomokuAI, _Position
from gomoku_game import GomokuGame

# Historical v1 evidence is bound to its archived source, not the promoted v2 file.
ROOT = Path(__file__).resolve().parent / "research" / "v1_archive"
MATCH_FILES = ("benchmark.json", "optimizations.json", "quality.json", "advanced.json")
STUDY_FILES = ("optimizations_ablations.json", "cache_fixed_depth.json",
               "quality_performance.json", "quality_intervals.json", "advanced_intervals.json")


def read(name):
    return json.loads((ROOT / "results" / name).read_text(encoding="utf-8"))


def check_sources(metadata):
    for name, expected in metadata["file_sha256"].items():
        actual = hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"Source changed since experiment: {name}")


def verify_pvs_study(data, *, quiet=False):
    check_sources(data)
    pairs = {}
    for row in data["records"]:
        pairs.setdefault((row["case"], row["repeat"]), []).append(row)
    expected_pairs = {(case, repeat) for case in range(len(data["positions"]))
                      for repeat in range(data["repeats"])}
    if set(pairs) != expected_pairs:
        raise ValueError("PVS measurement coverage differs from its positions/repeats")
    for key, rows in pairs.items():
        if len(rows) != 2 or {row["variant"] for row in rows} != {"alpha_beta", "pvs"}:
            raise ValueError(f"PVS measurement pair incomplete or duplicated: {key}")
        if len({(row["score"], row["move"]) for row in rows}) != 1:
            raise ValueError(f"PVS paired result mismatch: {key}")
    expected = {"cases": len(data["positions"]), "repeated_measurements": len(pairs),
                "score_matches": len(pairs), "move_matches": len(pairs)}
    if data["paired"] != expected:
        raise ValueError("PVS paired summary differs from its measurements")
    if quiet:
        seen = set()
        for case in data["positions"]:
            game = GomokuGame(case["N"], case["K"])
            for move in case["moves"]:
                game.play(tuple(move))
            if game.finished or game.board != case["board"] or game.current_player != case["player"]:
                raise ValueError("PVS quiet position differs from its legal move sequence")
            cells = tuple(value for row in game.board for value in row)
            key = (case["N"], case["K"], cells)
            if key in seen:
                raise ValueError("PVS quiet positions contain a duplicate board")
            seen.add(key)
            ai = GomokuAI(case["player"], case["N"], case["K"])
            state = _Position(ai, list(cells))
            if state.threats[1] or state.threats[2] or any(
                targets.bit_count() >= 2 for player in (1, 2)
                for targets in ai._forcing_targets(state, player).values()
            ):
                raise ValueError("PVS quiet position contains an immediate win or fork")
        from benchmark_pvs_quiet import summarize as summarize_pvs
        if data["summary"] != summarize_pvs(data["positions"], data["records"]):
            raise ValueError("PVS quiet timing summary differs from its measurements")
    return len(pairs)


def verify(course_zip=None):
    games_total = moves_total = own_calls = 0
    by_budget = {}
    previous = read("previous_losses.json")
    if previous["metadata"]["file_sha256"]["gomoku_ai.py"] != hashlib.sha256(
        (ROOT / "baselines" / "previous_ai.py").read_bytes()
    ).hexdigest():
        raise ValueError("Loss-analysis records do not match the frozen previous version")
    for name in MATCH_FILES:
        data = read(name)
        check_sources(data["metadata"])
        if data["summary"] != summarize(data["games"]):
            raise ValueError(f"Summary differs from raw matches: {name}")
        for record in data["games"]:
            game = GomokuGame(record["board"], record["win"])
            for move in record.get("opening", []):
                game.play(tuple(move))
            for move in record["moves"]:
                if move["error"] or move["elapsed_s"] > record["time_limit_s"]:
                    raise ValueError(f"Failed protocol/timing in {name}, game {record['game']}")
                if game.current_player != move["player"] or game.move_count + 1 != move["ply"]:
                    raise ValueError(f"Turn sequence mismatch in {name}")
                game.play(tuple(move["move"]))
                moves_total += 1
                agent = record["agent_a"] if move["player"] == record["a_color"] else record["agent_b"]
                if agent in ("gomoku_ai.GomokuAI", "gomoku_ai.MCTSAI"):
                    own_calls += 1
                    by_budget.setdefault(record["time_limit_s"], []).append(move["elapsed_s"])
            if not game.finished or game.winner != record["winner"]:
                raise ValueError(f"Final result mismatch in {name}, game {record['game']}")
            if record["a_color"] not in (1, 2):
                raise ValueError(f"Invalid A color in {name}, game {record['game']}")
            expected_outcome = "draw" if game.winner == 0 else (
                "win" if game.winner == record["a_color"] else "loss"
            )
            if record["outcome_a"] != expected_outcome:
                raise ValueError(f"Outcome mismatch in {name}, game {record['game']}")
            games_total += 1
    for name in STUDY_FILES:
        data = read(name)
        check_sources(data.get("metadata", data))
    development = json.loads((ROOT / "baselines" / "development_openings.json").read_text(encoding="utf-8"))
    excluded = {(r["N"], r["K"], tuple(map(tuple, r["moves"]))) for r in development["openings"]}
    pairs = {}
    for game in read("quality.json")["games"]:
        opening = (game["board"], game["win"], tuple(map(tuple, game["opening"])))
        if opening in excluded:
            raise ValueError("Held-out match reused a development opening")
        pairs.setdefault((game["kind"], opening), []).append((game["seed"], game["a_color"]))
    if any(len(pair) != 2 or {p[1] for p in pair} != {1, 2} or pair[0][0] != pair[1][0]
           for pair in pairs.values()):
        raise ValueError("Held-out opening duplicated or color pair missing")
    advanced = read("advanced.json")
    self_openings = {}
    paired_openings = {}
    for game in advanced["games"]:
        config = (game["board"], game["win"])
        opening = tuple(map(tuple, game["opening"]))
        if game["kind"] == "self_diverse":
            self_openings.setdefault(config, []).append((opening, game["a_color"]))
        else:
            paired_openings.setdefault((config, game["kind"]), []).append(
                (opening, game["seed"], game["a_color"])
            )
    for games in self_openings.values():
        if len({opening for opening, _ in games}) != len(games) or abs(
            sum(color == 1 for _, color in games) - sum(color == 2 for _, color in games)
        ) > 1:
            raise ValueError("Diverse self-play repeats an opening or unbalances A's color")
    by_config = {}
    for (config, kind), games in paired_openings.items():
        by_opening = {}
        for opening, seed, color in games:
            by_opening.setdefault(opening, []).append((seed, color))
        if any(len(pair) != 2 or {color for _, color in pair} != {1, 2}
               or pair[0][0] != pair[1][0] for pair in by_opening.values()):
            raise ValueError(f"Advanced color pair incomplete: {config}, {kind}")
        openings = set(by_opening)
        if config in by_config and by_config[config] != openings:
            raise ValueError(f"Advanced variants use different openings: {config}")
        by_config[config] = openings
    intervals = read("advanced_intervals.json")
    expected = pair_intervals(
        [g for g in advanced["games"] if g["kind"] != "self_diverse"], advanced["metadata"]["seed"]
    )
    if intervals["summary"] != expected:
        raise ValueError("Advanced paired intervals differ from raw games")
    quality = read("quality.json")
    if read("quality_intervals.json")["summary"] != pair_intervals(
        quality["games"], quality["metadata"]["seed"]
    ):
        raise ValueError("Quality paired intervals differ from raw games")
    performance = read("quality_performance.json")
    for case in range(len(performance["positions"])):
        variants = [r for r in performance["records"]
                    if r["case"] == case and r["variant"] != "previous"]
        if len(variants) != 3 * performance["repeats"]:
            raise ValueError("Current-variant measurements missing")
        signatures = {(r["score"], r["move"], r["nodes"]) for r in variants}
        if len(signatures) != 1:
            raise ValueError("Current-variant equal-tree comparison is inconsistent")
    for record in read("optimizations_ablations.json")["records"]:
        if record["error"]:
            raise ValueError("Ablation returned a protocol error")
    pvs_pairs = verify_pvs_study(read("pvs_exploration.json"))
    quiet_pvs = read("pvs_quiet.json")
    pvs_pairs += verify_pvs_study(quiet_pvs, quiet=True)
    official = read("arena_checks.json")
    for record in official:
        check_sources(record)
        if record["returncode"] or record["stderr"]:
            raise ValueError("Official judge check failed")
        games = [line for line in record["stdout"].splitlines() if line.startswith("Game ")]
        if len(games) != 2 or any("-in-a-row]" not in line and "[board full]" not in line for line in games):
            raise ValueError("Official judge reported a forfeit or incomplete match")
    original = None
    if course_zip:
        with zipfile.ZipFile(course_zip) as archive:
            for name in ("arena.py", "random_ai.py"):
                members = [entry for entry in archive.namelist() if Path(entry).name == name]
                if len(members) != 1 or archive.read(members[0]) != (ROOT / name).read_bytes():
                    raise ValueError(f"Course file differs: {name}")
        original = "byte-identical"
    latency = []
    for budget, times in sorted(by_budget.items()):
        ordered = sorted(times)
        latency.append({"budget_s": budget, "calls": len(times), "mean_s": statistics.mean(times),
                        "p95_s": ordered[int(0.95 * (len(ordered) - 1))], "max_s": max(times)})
    return {"replayed_games": games_total, "timed_moves": moves_total, "current_ai_calls": own_calls,
             "outcome_labels_verified": games_total,
             "latency": latency, "protocol_failures": 0, "source_hashes_match": True,
             "diverse_self_openings": {f"{n},{k}": len(games) for (n, k), games in self_openings.items()},
             "paired_ablation_openings": {f"{n},{k}": len(openings) for (n, k), openings in by_config.items()},
             "fixed_depth_measurements": len(performance["records"]),
             "equal_tree_measurements": sum(
                 row["variant"] != "previous" for row in performance["records"]
             ),
             "pvs_paired_measurements": pvs_pairs,
             "pvs_quiet_positions": len(quiet_pvs["positions"]),
             "official_judge_runs": len(official), "course_files": original}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--course-zip", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "verification.json")
    args = parser.parse_args()
    result = verify(args.course_zip)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
