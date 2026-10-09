"""Fixed-depth PVS comparison on roots without immediate wins or forks."""

import argparse
import hashlib
import json
import platform
import random
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path

from benchmark_pvs import run_variant
from gomoku_ai import GomokuAI as AlphaBetaAI, _Position
from gomoku_game import GomokuGame
from pvs_ai import GomokuAI as PVSAI

ROOT = Path(__file__).resolve().parent


def quiet_positions(seed, count=12):
    rng = random.Random(seed)
    cases = []
    seen = set()
    for n, k, depth in ((7, 4, 2), (7, 4, 3), (9, 4, 2), (9, 4, 3)):
        accepted = 0
        center = n // 2
        choices = [(r, c) for r in range(max(0, center - 3), min(n, center + 4))
                   for c in range(max(0, center - 3), min(n, center + 4))]
        while accepted < count:
            game = GomokuGame(n, k)
            moves = rng.sample(choices, 12)
            for move in moves:
                game.play(move)
                if game.finished:
                    break
            if game.finished:
                continue
            cells = tuple(value for row in game.board for value in row)
            key = (n, k, cells)
            if key in seen:
                continue
            ai = AlphaBetaAI(game.current_player, n, k)
            position = _Position(ai, list(cells))
            if position.threats[1] or position.threats[2]:
                continue
            if any(targets.bit_count() >= 2 for player in (1, 2)
                   for targets in ai._forcing_targets(position, player).values()):
                continue
            seen.add(key)
            cases.append({"N": n, "K": k, "depth": depth, "board": game.board,
                          "player": game.current_player, "moves": moves})
            accepted += 1
    return cases


def summarize(positions, records):
    summary = []
    configs = sorted({(case["N"], case["K"], case["depth"]) for case in positions})
    for n, k, depth in configs:
        indices = [i for i, case in enumerate(positions)
                   if (case["N"], case["K"], case["depth"]) == (n, k, depth)]
        for variant in ("alpha_beta", "pvs"):
            rows = [row for row in records if row["case"] in indices and row["variant"] == variant]
            medians = [statistics.median(row["elapsed_s"] for row in rows if row["case"] == i)
                       for i in indices]
            summary.append({"N": n, "K": k, "depth": depth, "variant": variant,
                            "positions": len(indices), "measurements": len(rows),
                            "mean_case_median_ms": statistics.mean(medians) * 1000,
                            "mean_nodes": statistics.mean(row["nodes"] for row in rows),
                            "mean_pvs_researches": statistics.mean(row["pvs_researches"] for row in rows)})
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "pvs_quiet.json")
    args = parser.parse_args()
    seed, repeats = 20260930, 3
    cases = quiet_positions(seed)
    variants = {"alpha_beta": AlphaBetaAI, "pvs": PVSAI}
    rng = random.Random(seed)
    records = []
    for index, case in enumerate(cases):
        for repeat in range(repeats):
            names = list(variants)
            rng.shuffle(names)
            pair = {}
            for order, name in enumerate(names):
                result = run_variant(variants[name], case)
                records.append({"case": index, "repeat": repeat, "variant": name,
                                "order": order, **result})
                pair[name] = result
            if (pair["alpha_beta"]["score"], pair["alpha_beta"]["move"]) != (
                pair["pvs"]["score"], pair["pvs"]["move"]
            ):
                raise AssertionError(f"PVS result mismatch on quiet case {index}")
    pairs = len(cases) * repeats
    output = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version, "platform": platform.platform(),
        "seed": seed, "budget_s": 5.0, "repeats": repeats,
        "notes": "Distinct twelve-stone legal roots, with no immediate winning square or "
                 "prospective fork for either color. Threat search and iterative deepening "
                 "are disabled; candidate/evaluation/ordering/TT rules are shared. Fresh "
                 "agents per run, randomized variant order. Time excludes construction and "
                 "position initialization. Mean of per-case medians of three repeats.",
        "file_sha256": {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                        for name in ("gomoku_ai.py", "gomoku_game.py", "pvs_ai.py",
                                     "benchmark_pvs.py", "benchmark_pvs_quiet.py")},
        "positions": cases, "records": records, "summary": summarize(cases, records),
        "paired": {"cases": len(cases), "repeated_measurements": pairs,
                   "score_matches": pairs, "move_matches": pairs},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for row in output["summary"]:
        print(row)
    print(output["paired"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
