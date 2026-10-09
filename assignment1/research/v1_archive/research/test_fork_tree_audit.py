"""Counterexamples for the supplemental audit; frozen evidence stays untouched."""

import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from research.fork_split import VARIANTS
from research.study_forks import digest
from research.verify_fork_trees import main, reexecute_tree, verify_trees

ROOT = Path(__file__).resolve().parent


class ForkTreeAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixtures = {}
        for balanced, directory in ((False, "results"), (True, "results_balanced")):
            original = json.loads((ROOT / directory / "plan.json").read_text(encoding="utf-8"))
            plan = {**original, "cases": [original["cases"][0]], "repeats": 2, "depths": [2]}
            records = []
            for variant in VARIANTS:
                depth = plan["root_depth"] if balanced else 2
                result = reexecute_tree(plan["cases"][0], variant, depth, balanced=balanced)
                for repeat in range(2):
                    records.append({**result, "case": plan["cases"][0]["id"],
                                    "variant": variant, "depth": depth,
                                    "repeat": repeat, "completed": True})
            cls.fixtures[balanced] = plan, {"plan_sha256": digest(plan), "records": records}

    def fixtures_copy(self, balanced):
        return copy.deepcopy(self.fixtures[balanced])

    def test_genuine_repeated_records_reexecute_once_per_tree(self):
        for balanced in self.fixtures:
            with self.subTest(balanced=balanced):
                plan, data = self.fixtures_copy(balanced)
                with patch("research.verify_fork_trees.reexecute_tree", wraps=reexecute_tree) as rerun:
                    result = verify_trees(plan, data, balanced=balanced)
                self.assertEqual(result["completed_records_verified"], 8)
                self.assertEqual(result["independently_reexecuted_trees"], 4)
                self.assertEqual(rerun.call_count, 4)

    def test_changed_score_rejected_even_in_all_repeats(self):
        for balanced in self.fixtures:
            with self.subTest(balanced=balanced):
                plan, data = self.fixtures_copy(balanced)
                for row in data["records"]:
                    row["score"] += 1
                with self.assertRaisesRegex(ValueError, "field score"):
                    verify_trees(plan, data, balanced=balanced)

    def test_changed_legal_move_is_rejected(self):
        for balanced in self.fixtures:
            with self.subTest(balanced=balanced):
                plan, data = self.fixtures_copy(balanced)
                row = data["records"][0]
                n = plan["cases"][0]["N"]
                row["move"] = next(r * n + c for r, line in enumerate(plan["cases"][0]["board"])
                                   for c, cell in enumerate(line) if cell == 0 and r * n + c != row["move"])
                with self.assertRaisesRegex(ValueError, "field move"):
                    verify_trees(plan, data, balanced=balanced)

    def test_changed_work_counts_and_restoration_flags_are_rejected(self):
        for balanced in self.fixtures:
            fields = ["root_candidates", "nodes", "q_nodes",
                      "state_restored" if balanced else "tt_hits"]
            for field in fields:
                with self.subTest(balanced=balanced, field=field):
                    plan, data = self.fixtures_copy(balanced)
                    data["records"][0][field] = False if field == "state_restored" else \
                        data["records"][0][field] + 1
                    with self.assertRaisesRegex(ValueError, f"field {field}"):
                        verify_trees(plan, data, balanced=balanced)

    def test_missing_or_duplicate_measurement_is_rejected(self):
        for balanced in self.fixtures:
            for duplicate in (False, True):
                with self.subTest(balanced=balanced, duplicate=duplicate):
                    plan, data = self.fixtures_copy(balanced)
                    if duplicate:
                        data["records"].append(copy.deepcopy(data["records"][0]))
                    else:
                        data["records"].pop()
                    with self.assertRaises(ValueError):
                        verify_trees(plan, data, balanced=balanced)

    def test_completed_flag_and_result_types_are_not_coerced(self):
        for balanced in self.fixtures:
            for field in ("completed", "nodes"):
                with self.subTest(balanced=balanced, field=field):
                    plan, data = self.fixtures_copy(balanced)
                    data["records"][0][field] = int(data["records"][0][field]) if field == "completed" \
                        else float(data["records"][0][field])
                    with self.assertRaises(ValueError):
                        verify_trees(plan, data, balanced=balanced)

    def test_incomplete_records_are_explicitly_not_verified_as_results(self):
        plan, data = self.fixtures_copy(False)
        data["records"][0].update(completed=False, score=None, move=None)
        result = verify_trees(plan, data)
        self.assertEqual(result["incomplete_records_not_semantically_verified"], 1)
        self.assertEqual(result["completed_records_verified"], 7)
        data["records"][0]["score"] = 1
        with self.assertRaisesRegex(ValueError, "unfinished"):
            verify_trees(plan, data)

    def test_historical_elapsed_times_are_not_claimed_reproducible(self):
        plan, data = self.fixtures_copy(False)
        for row in data["records"]:
            row["elapsed_s"] = -1
        result = verify_trees(plan, data)
        self.assertFalse(result["historical_timings_or_public_moves_reexecuted"])
        # The legacy structural audit still validates timings before this supplement.

    def test_changed_plan_is_rejected(self):
        plan, data = self.fixtures_copy(False)
        plan["seed"] += 1
        with self.assertRaisesRegex(ValueError, "plan"):
            verify_trees(plan, data)

    def test_existing_output_cannot_be_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "verification.json"
            path.write_text("keep", encoding="utf-8")
            with self.assertRaises(SystemExit):
                main(["--output", str(path)])
            self.assertEqual(path.read_text(encoding="utf-8"), "keep")


if __name__ == "__main__":
    unittest.main(verbosity=2)
