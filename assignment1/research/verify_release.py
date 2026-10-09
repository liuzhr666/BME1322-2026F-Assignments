"""Replay official-v2 course experiments, without rerunning timed matches."""

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

from benchmark import summarize
from gomoku_game import GomokuGame

ROOT = Path(__file__).resolve().parents[1]


def verify_records(plan, data):
    """Check the frozen grid, source versions, legal results and recorded times."""
    metadata = data["metadata"]
    for name, expected in plan["file_sha256"].items():
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"release source changed: {name}")
        if name != plan["candidate"] and metadata["file_sha256"].get(name) != expected:
            raise ValueError(f"experiment source differs from plan: {name}")
    if (metadata["seed"] != plan["seed"] or metadata["time_limit_s"] != plan["budget_s"]
            or metadata["command"] != plan["benchmark_command"]):
        raise ValueError("experiment command/seed/budget differs from plan")
    expected = Counter()
    for n, k in plan["configs"]:
        for kind, count in (("random", plan["random_games_per_config"]),
                            ("self", plan["self_games_per_config"])):
            for index in range(count):
                expected[kind, n, k, 6, index + 1] = 1
    for depth in plan["depths"]:
        for index in range(plan["depth_games_per_depth"]):
            expected["depth", 9, 4, depth, index + 1] = 1
    actual = Counter((g["kind"], g["board"], g["win"], g["depth"], g["game"])
                     for g in data["games"])
    if actual != expected or len(data["games"]) != plan["expected_games"]:
        raise ValueError("missing, duplicated or unexpected release games")
    moves = 0
    for record in data["games"]:
        n, k, index = record["board"], record["win"], record["game"] - 1
        other = "gomoku_ai.GomokuAI" if record["kind"] == "self" else "random_ai.GomokuAI"
        if (record["a_color"] != 1 + index % 2
                or record["seed"] != plan["seed"] + n * 100000 + k * 1000 + index
                or record["time_limit_s"] != plan["budget_s"]
                or record["agent_a"] != "gomoku_ai.GomokuAI" or record["agent_b"] != other
                or record["opening"] or record["options"]):
            raise ValueError("release role/seed/agent/opening mismatch")
        game = GomokuGame(n, k)
        for row in record["moves"]:
            elapsed, move = row["elapsed_s"], row["move"]
            if (row["error"] is not None or type(elapsed) not in (int, float)
                    or not math.isfinite(elapsed) or not 0 <= elapsed <= plan["budget_s"]
                    or not isinstance(move, (list, tuple)) or len(move) != 2
                    or any(type(v) is not int for v in move)
                    or row["ply"] != game.move_count + 1
                    or row["player"] != game.current_player):
                raise ValueError("release move protocol/recorded timing mismatch")
            game.play(tuple(move))
            moves += 1
        outcome = ("draw" if game.winner == 0 else
                   "win" if game.winner == record["a_color"] else "loss")
        reason = "board full" if game.winner == 0 else f"{k}-in-a-row"
        if (not game.finished or game.winner != record["winner"]
                or outcome != record["outcome_a"] or reason != record["reason"]):
            raise ValueError("release outcome disagrees with independent rule replay")
    if data["summary"] != summarize(data["games"]):
        raise ValueError("release summary differs from raw games")
    return {
        "replayed_games": len(data["games"]), "timed_moves": moves,
        "random_games": sum(g["kind"] == "random" for g in data["games"]),
        "self_games": sum(g["kind"] == "self" for g in data["games"]),
        "depth_games": sum(g["kind"] == "depth" for g in data["games"]),
        "protocol_failures": 0, "balanced_colors_and_complete_grid": True,
        "source_hashes_match": True, "summary_matches": True,
        "scope": "Independent rule replay and recorded-time bounds, not a rerun of wall-clock measurements.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=ROOT / "research/release_results")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.output and args.output.exists():
        parser.error("preserve existing audit output; choose a fresh path")
    read = lambda name: json.loads((args.directory / name).read_text(encoding="utf-8"))
    result = verify_records(read("plan.json"), read("benchmark_v2.json"))
    if args.output:
        args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                               encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
