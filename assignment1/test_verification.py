"""Audit regressions and the supplementary quiet-root PVS study."""

import copy
import unittest
from unittest.mock import patch

from benchmark import summarize
from benchmark_pvs import run_variant
from benchmark_pvs_quiet import quiet_positions
from gomoku_ai import GomokuAI, _Position
from gomoku_game import GomokuGame
from pvs_ai import GomokuAI as PVSAI
import verify_results


class VerificationTests(unittest.TestCase):
    def changed_read(self, filename, change):
        original_read = verify_results.read

        def read(name):
            data = original_read(name)
            if name == filename:
                change(data)
            return data

        return patch.object(verify_results, "read", side_effect=read)

    def test_saved_experiments_pass(self):
        result = verify_results.verify()
        self.assertEqual(result["replayed_games"], 744)
        self.assertEqual(result["outcome_labels_verified"], 744)
        self.assertEqual(result["pvs_paired_measurements"], 288)
        self.assertEqual(result["pvs_quiet_positions"], 48)
        self.assertIsNone(result["course_files"])

    def test_rejects_wrong_outcome_even_with_matching_summary(self):
        for outcome in ("loss", "draw"):
            with self.subTest(outcome=outcome):
                def change(data):
                    self.assertEqual(data["games"][0]["outcome_a"], "win")
                    data["games"][0]["outcome_a"] = outcome
                    data["summary"] = summarize(data["games"])

                with self.changed_read("benchmark.json", change):
                    with self.assertRaisesRegex(ValueError, "Outcome mismatch"):
                        verify_results.verify()

    def test_rejects_wrong_a_color_even_with_matching_summary(self):
        def change(data):
            game = data["games"][0]
            game["a_color"] = 3 - game["a_color"]
            data["summary"] = summarize(data["games"])

        with self.changed_read("benchmark.json", change):
            with self.assertRaisesRegex(ValueError, "Outcome mismatch"):
                verify_results.verify()

    def test_rejects_wrong_quality_interval(self):
        def change(data):
            data["summary"][0]["paired_bootstrap_95"] = [0.0, 1.0]

        with self.changed_read("quality_intervals.json", change):
            with self.assertRaisesRegex(ValueError, "Quality paired intervals"):
                verify_results.verify()

    def test_rejects_mismatched_or_duplicate_pvs_pair(self):
        original = verify_results.read("pvs_quiet.json")
        for duplicate in (False, True):
            with self.subTest(duplicate=duplicate):
                data = copy.deepcopy(original)
                if duplicate:
                    data["records"].append(copy.deepcopy(data["records"][0]))
                    message = "incomplete or duplicated"
                else:
                    data["records"][0]["score"] += 1
                    message = "paired result mismatch"
                with self.assertRaisesRegex(ValueError, message):
                    verify_results.verify_pvs_study(data, quiet=True)

    def test_rejects_fork_in_declared_quiet_position(self):
        data = verify_results.read("pvs_quiet.json")
        case = data["positions"][0]
        game = GomokuGame(case["N"], case["K"])
        moves = [(3, 2), (0, 0), (3, 3), (6, 6)]
        for move in moves:
            game.play(move)
        case.update(board=game.board, player=game.current_player, moves=moves)
        with self.assertRaisesRegex(ValueError, "immediate win or fork"):
            verify_results.verify_pvs_study(data, quiet=True)


class QuietPVSTests(unittest.TestCase):
    def test_generation_is_reproducible_distinct_and_quiet(self):
        cases = quiet_positions(20260930, count=2)
        self.assertEqual(cases, quiet_positions(20260930, count=2))
        self.assertEqual(len(cases), 8)
        seen = set()
        for case in cases:
            game = GomokuGame(case["N"], case["K"])
            for move in case["moves"]:
                game.play(move)
            self.assertFalse(game.finished)
            self.assertEqual(game.board, case["board"])
            self.assertEqual(game.current_player, case["player"])
            cells = tuple(value for row in game.board for value in row)
            key = (case["N"], case["K"], cells)
            self.assertNotIn(key, seen)
            seen.add(key)
            ai = GomokuAI(case["player"], case["N"], case["K"])
            state = _Position(ai, list(cells))
            self.assertFalse(state.threats[1] or state.threats[2])
            for player in (1, 2):
                self.assertFalse(any(targets.bit_count() >= 2
                                     for targets in ai._forcing_targets(state, player).values()))

    def test_quiet_fixed_depth_results_match_and_restore(self):
        for case in quiet_positions(20260930, count=1):
            alpha_beta = run_variant(GomokuAI, case)
            pvs = run_variant(PVSAI, case)
            self.assertEqual((alpha_beta["score"], alpha_beta["move"]),
                             (pvs["score"], pvs["move"]))


if __name__ == "__main__":
    unittest.main()
