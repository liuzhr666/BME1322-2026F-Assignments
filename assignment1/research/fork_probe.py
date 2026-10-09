"""What does the fork-prevention filter actually cost, and does it cost strength?

The split study (research/study_forks.py) showed the extra nodes all come from
prevention, but not *how*. This probe separates the two branches of
_fork_defenses on fork-bearing positions:

  non-empty return -> search is restricted to that small defense set at every
                      quiescence node (median ~5 moves, but repeated).
  empty return     -> the code proves no defense exists and scores -MATE
                      immediately, which is an early exit that SAVES work.

So "the filter narrows candidates" is only half true, and it is not obviously
harmful. This probe measures, per position, whether turning prevention off
changes the depth-3 search value or the chosen root move at equal depth.

Fixed depth only: budget effects are already measured in the split study.
"""

import argparse
import hashlib
import json
import platform
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from gomoku_ai import GomokuAI as SubmittedAI, _Position
from research.fork_split import AttackOnlyAI, NeitherAI, PreventionOnlyAI, SplitForkAI
from research.study_forks import make_cases, board_key

ROOT = Path(__file__).resolve().parent
ASSIGNMENT = ROOT.parent
SOURCE_FILES = (
    "gomoku_ai.py", "research/fork_split.py", "research/study_forks.py",
    "research/fork_probe.py",
)


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def fork_pressure(ai, case):
    """Count, over a depth-limited search, how _fork_defenses returned.

    Returns (non_empty, empty, sizes). Injected only for the variants that
    call the filter at all, so counts are comparable within a variant.
    """
    counts = {"non_empty": 0, "empty": 0, "sizes": []}
    original = type(ai)._fork_defenses

    def wrapper(self, position, player, attacks):
        result = original(self, position, player, attacks)
        if result is None:
            pass
        elif result:
            counts["non_empty"] += 1
            counts["sizes"].append(len(result))
        else:
            counts["empty"] += 1
        return result

    type(ai)._fork_defenses = wrapper
    try:
        _, cells, _, fallback = ai._prepare(case["board"], 5)
        state = _Position(ai, cells)
        value = ai._search_root(state, 3, fallback)
    finally:
        type(ai)._fork_defenses = original
    return counts, value


def root_move(ai, case, depth=3):
    _, cells, _, fallback = ai._prepare(case["board"], 5)
    state = _Position(ai, cells)
    result = ai._search_root(state, depth, fallback)
    return result


def run(cases, variants, depth):
    records = []
    for case in cases:
        row = {"case": case["id"], "N": case["N"], "K": case["K"],
               "family": case["family"], "variants": {}}
        for name in variants:
            cls = {"both": SplitForkAI, "attack_only": AttackOnlyAI,
                   "prevention_only": PreventionOnlyAI, "neither": NeitherAI}[name]
            ai = cls(case["player"], case["N"], case["K"])
            counts, result = fork_pressure(ai, case)
            row["variants"][name] = {
                "non_empty": counts["non_empty"], "empty": counts["empty"],
                "median_defense_size": (sorted(counts["sizes"])[len(counts["sizes"]) // 2]
                                        if counts["sizes"] else None),
                "value": result[0] if isinstance(result, tuple) else result,
                "move": result[1] if isinstance(result, tuple) and len(result) > 1 else None,
            }
        records.append(row)
    return records


def summarize(records, variants):
    out = []
    for a, b in (("both", "prevention_only"), ("both", "attack_only"),
                 ("prevention_only", "attack_only"), ("both", "neither")):
        same_value = sum(r["variants"][a]["value"] == r["variants"][b]["value"] for r in records)
        same_move = sum(r["variants"][a]["move"] == r["variants"][b]["move"] for r in records)
        both_fork = sum((r["variants"][a]["non_empty"] + r["variants"][a]["empty"]) > 0 for r in records)
        out.append({"a": a, "b": b, "positions": len(records),
                    "same_value": same_value, "same_move": same_move,
                    "positions_where_a_consulted_filter": both_fork})
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=int, default=6)
    parser.add_argument("--seed", type=int, default=20261010)
    parser.add_argument("--depth", type=int, default=3)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "fork_probe.json")
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("output exists; choose a new path to preserve previous evidence")

    configs = ((9, 4), (15, 5))
    cases = make_cases(args.seed, args.cases, configs)
    variants = ("both", "attack_only", "prevention_only", "neither")
    records = run(cases, variants, args.depth)
    payload = {
        "metadata": {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "python": sys.version, "platform": platform.platform(),
            "seed": args.seed, "cases_per_family": args.cases,
            "configs": configs, "depth": args.depth, "variants": list(variants),
            "file_sha256": {name: hashlib.sha256((ASSIGNMENT / name).read_bytes()).hexdigest()
                            for name in SOURCE_FILES},
            "notes": "Fixed-depth probe of _fork_defenses branches on fork-bearing "
                     "positions. Not a strength claim; a mechanism measurement.",
        },
        "records": records,
        "summary": summarize(records, variants),
    }
    payload["metadata"]["self_sha256"] = digest(payload["records"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(payload["summary"], ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
