"""Reproducible fixed-depth comparison of Alpha-Beta and PVS."""

import hashlib
import json
import random
import statistics
import time
from pathlib import Path

from gomoku_ai import GomokuAI as AlphaBetaAI, _Position
from gomoku_game import GomokuGame
from pvs_ai import GomokuAI as PVSAI

ROOT = Path(__file__).resolve().parent


def quiet_positions(seed, count=12):
    rng = random.Random(seed)
    cases = []
    for n, k, stones, depth in (
        (7, 4, 8, 2),
        (7, 4, 8, 3),
        (9, 4, 8, 2),
        (9, 4, 8, 3),
    ):
        accepted = 0
        center = n // 2
        choices = [
            (row, col)
            for row in range(max(0, center - 3), min(n, center + 4))
            for col in range(max(0, center - 3), min(n, center + 4))
        ]
        while accepted < count:
            game = GomokuGame(n, k)
            for move in rng.sample(choices, stones):
                game.play(move)
                if game.finished:
                    break
            if game.finished:
                continue
            ai = AlphaBetaAI(game.current_player, n, k)
            position = _Position(ai, [value for row in game.board for value in row])
            if position.threats[1] or position.threats[2]:
                continue
            cases.append(
                {
                    "N": n,
                    "K": k,
                    "depth": depth,
                    "board": game.board,
                    "player": game.current_player,
                }
            )
            accepted += 1
    return cases


def state_signature(position):
    return (
        tuple(position.cells),
        tuple(position.bitboards),
        tuple(tuple(row) for row in position.counts),
        tuple(tuple(sorted(threats.items())) for threats in position.threats),
        tuple(tuple(sorted(windows)) for windows in position.forcing_windows),
        tuple(position.priorities),
        tuple(position.near),
        tuple(position.masks),
        position.score,
        tuple(position.line_scores),
        tuple(position.strategic_line_scores),
        position.pattern_score,
        position.strategic_score,
    )


def run_variant(cls, case):
    ai = cls(case["player"], case["N"], case["K"])
    ai.use_threat_search = False
    ai.iterative_deepening = False
    started, cells, _, fallback = ai._prepare(case["board"], 5.0)
    position = _Position(ai, cells)
    before = state_signature(position)
    search_started = time.perf_counter()
    ai._deadline = search_started + 5.0
    score, move = ai._search_root(position, case["depth"], fallback)
    elapsed = time.perf_counter() - search_started
    if state_signature(position) != before:
        raise AssertionError("search did not restore the incremental position")
    return {
        "score": score,
        "move": move,
        "elapsed_s": elapsed,
        "nodes": ai.stats["nodes"],
        "cutoffs": ai.stats["cutoffs"],
        "pvs_researches": ai.stats.get("pvs_researches", 0),
    }


def main():
    seed = 20260929
    cases = quiet_positions(seed)
    variants = {"alpha_beta": AlphaBetaAI, "pvs": PVSAI}
    records = []
    for case_index, case in enumerate(cases):
        for repeat in range(3):
            pair = {}
            for name, cls in variants.items():
                result = run_variant(cls, case)
                row = {
                    "case": case_index,
                    "repeat": repeat,
                    "variant": name,
                    **result,
                }
                records.append(row)
                pair[name] = result
            if pair["alpha_beta"]["score"] != pair["pvs"]["score"]:
                raise AssertionError(f"score mismatch on case {case_index}")
            if pair["alpha_beta"]["move"] != pair["pvs"]["move"]:
                raise AssertionError(f"move mismatch on case {case_index}")

    summary = []
    for name in variants:
        rows = [row for row in records if row["variant"] == name]
        case_medians = []
        for case_index in range(len(cases)):
            case_rows = [row for row in rows if row["case"] == case_index]
            case_medians.append(statistics.median(row["elapsed_s"] for row in case_rows))
        summary.append(
            {
                "variant": name,
                "measurements": len(rows),
                "mean_ms": statistics.mean(row["elapsed_s"] for row in rows) * 1000,
                "median_case_ms": statistics.median(case_medians) * 1000,
                "mean_nodes": statistics.mean(row["nodes"] for row in rows),
                "mean_cutoffs": statistics.mean(row["cutoffs"] for row in rows),
                "mean_pvs_researches": statistics.mean(row["pvs_researches"] for row in rows),
            }
        )

    paired = {
        "cases": len(cases),
        "repeated_measurements": len(cases) * 3,
        "score_matches": len(cases) * 3,
        "move_matches": len(cases) * 3,
    }
    output = {
        "seed": seed,
        "budget_s": 5.0,
        "repeats": 3,
        "notes": (
            "Quiet legal positions generated from a 7x7 center region after eight stones. "
            "Threat search and iterative deepening are disabled; both variants share the "
            "same candidate generation, evaluation, ordering and transposition table. "
            "This is an isolated fixed-depth experiment and is not part of the 744 formal games."
        ),
        "file_sha256": {
            name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
            for name in ("gomoku_ai.py", "pvs_ai.py", "benchmark_pvs.py")
        },
        "positions": cases,
        "records": records,
        "summary": summary,
        "paired": paired,
    }
    path = ROOT / "results" / "pvs_exploration.json"
    path.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for row in summary:
        print(row)
    print(paired)


if __name__ == "__main__":
    main()
