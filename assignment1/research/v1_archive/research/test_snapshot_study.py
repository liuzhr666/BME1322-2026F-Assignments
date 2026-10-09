"""Synthetic fixtures remain in memory; auditor rejects synchronized corruption."""

import copy
import unittest
from unittest.mock import patch

from research.balanced_positions import canonical_key, make_cases
from research.snapshot_undo import VARIANTS
from research.study_forks import digest
from research.study_snapshot_undo import summarize_fixed, summarize_public
from research.verify_snapshot_undo import root_hash, verify


class SnapshotAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        a, _ = make_cases(601609301, 1)
        excluded = {canonical_key(c["N"], c["K"], c["board"]) for c in a}
        b, _ = make_cases(701609301, 1, excluded=excluded)
        cases = [{**c, "source_id": c["id"], "id": cohort + "/" + c["id"], "cohort": cohort}
                 for cohort, rows in (("development", a), ("validation", b)) for c in rows]
        plan = {
            "seed": 601609301, "cases": cases, "per_color": 1, "depths": [2],
            "fixed_repeats": 1, "times": [.1, .3], "public_repeats": 1,
            "memory_cases": [c["id"] for c in cases], "memory_depth": 2,
            "expected_fixed_records": 64, "expected_public_records": 128,
            "expected_memory_records": 64,
        }
        fixed, public, memory = [], [], []
        for c in cases:
            cell = next(r * c["N"] + col for r, row in enumerate(c["board"])
                        for col, value in enumerate(row) if value == 0)
            state = root_hash(c)
            for order, variant in enumerate(VARIANTS):
                result = {
                    "case": c["id"], "variant": variant, "order": order,
                    "completed": True, "score": 1, "move": cell, "elapsed_s": .01,
                    "search": {"nodes": 1, "q_nodes": 1, "depth": 0},
                    "candidates_sha256": digest([cell]), "cache_sha256": digest({}),
                    "before_sha256": state, "after_sha256": state,
                    "undo_stack_empty": True, "peak_undo_depth": 1 if variant == "snapshot" else 0,
                }
                fixed.append({**result, "depth": 2, "repeat": 0})
                memory.append({**result, "peak_traced_bytes": 1000})
                for t in plan["times"]:
                    public.append({"case": c["id"], "variant": variant, "order": order,
                                   "budget_s": t, "repeat": 0, "move": divmod(cell, c["N"]),
                                   "elapsed_s": .01, "error": None, "search": {"depth": 1}})
        cls.plan = plan
        cls.fixed = {"plan_sha256": digest(plan), "complete": True, "records": fixed,
                     "summary": summarize_fixed(plan, fixed)}
        cls.public = {"plan_sha256": digest(plan), "complete": True, "records": public,
                      "summary": summarize_public(plan, public)}
        cls.memory = {"plan_sha256": digest(plan), "records": memory}

    def audit(self, fixed=None, public=None, memory=None, recheck=False):
        return verify(self.plan, fixed or self.fixed, public or self.public, memory or self.memory,
                      check_sources=False, recheck_trees=recheck)

    def test_valid_fixture_grids_and_states(self):
        result = self.audit()
        self.assertEqual(result["equal_tree_completed_pairs"], 32)
        self.assertEqual(result["public_calls"], 128)

    def test_one_variant_score_change_rejected(self):
        fixed = copy.deepcopy(self.fixed)
        fixed["records"][0]["score"] += 1
        with self.assertRaisesRegex(ValueError, "equal-tree"):
            self.audit(fixed=fixed)

    def test_both_scores_changed_with_synced_summary_fail_independent_reexecution(self):
        fixed = copy.deepcopy(self.fixed)
        fixed["records"][0]["score"] += 1
        fixed["records"][1]["score"] += 1
        fixed["summary"] = summarize_fixed(self.plan, fixed["records"])

        def reference(case, variant, depth):
            return next(r for r in self.fixed["records"]
                        if (r["case"], r["variant"], r["depth"]) == (case["id"], variant, depth))

        with patch("research.verify_snapshot_undo.independent_tree", side_effect=reference):
            with self.assertRaisesRegex(ValueError, "independent tree"):
                self.audit(fixed=fixed, recheck=True)

    def test_repeated_measurement_rejected(self):
        fixed = copy.deepcopy(self.fixed)
        fixed["records"][-1] = fixed["records"][0]
        with self.assertRaisesRegex(ValueError, "duplicate fixed"):
            self.audit(fixed=fixed)

    def test_state_hash_or_stack_failure_rejected(self):
        for field, value in (("after_sha256", "wrong"), ("undo_stack_empty", False)):
            fixed = copy.deepcopy(self.fixed)
            fixed["records"][0][field] = value
            with self.assertRaisesRegex(ValueError, "state/timing"):
                self.audit(fixed=fixed)

    def test_modified_speed_interval_rejected(self):
        fixed = copy.deepcopy(self.fixed)
        fixed["summary"][0]["case_bootstrap_ratio_95"][0] = .1
        with self.assertRaisesRegex(ValueError, "interval"):
            self.audit(fixed=fixed)

    def test_time_budgets_are_not_pooled(self):
        public = copy.deepcopy(self.public)
        for row in public["records"]:
            row["search"]["depth"] = 1 if row["budget_s"] == .1 else 4
        summary = summarize_public(self.plan, public["records"])
        for row in summary:
            self.assertEqual(row["mean_completed_depth"], 1 if row["budget_s"] == .1 else 4)

    def test_public_timeout_rejected(self):
        public = copy.deepcopy(self.public)
        public["records"][0]["elapsed_s"] = .11
        with self.assertRaisesRegex(ValueError, "protocol/timing"):
            self.audit(public=public)

    def test_missing_public_pair_rejected(self):
        public = copy.deepcopy(self.public)
        public["records"].pop()
        with self.assertRaisesRegex(ValueError, "public pair grid"):
            self.audit(public=public)

    def test_memory_run_tree_mismatch_rejected(self):
        memory = copy.deepcopy(self.memory)
        memory["records"][0]["cache_sha256"] = "changed"
        with self.assertRaisesRegex(ValueError, "memory-run tree"):
            self.audit(memory=memory)


if __name__ == "__main__":
    unittest.main()
