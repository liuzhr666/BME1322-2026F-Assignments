"""Checks for the diverse opening schedule and controlled AI variants."""

import unittest

from benchmark_advanced import (
    CoordinateOrderAI,
    NoForkDefenseAI,
    WindowOnlyAI,
    distinct_openings,
)
from gomoku_ai import GomokuAI
from gomoku_game import GomokuGame


class AdvancedStudyTests(unittest.TestCase):
    def test_openings_are_distinct_legal_and_exclude_previous_group(self):
        for n, k in ((5, 3), (9, 4), (15, 5)):
            seen = set()
            first = distinct_openings(n, k, 841, 12, seen)
            second = distinct_openings(n, k, 841, 12, seen)
            self.assertEqual(len(seen), 24)
            self.assertTrue({tuple(moves) for _, moves in first}.isdisjoint(
                {tuple(moves) for _, moves in second}
            ))
            for _, moves in first + second:
                game = GomokuGame(n, k)
                for move in moves:
                    game.play(move)
                self.assertFalse(game.finished)
                self.assertEqual(game.move_count, 2)

    def test_variants_change_only_the_intended_switch(self):
        baseline = GomokuAI(1, 9, 4)
        switches = ("use_pattern_eval", "use_move_ordering", "use_fork_defense")
        for cls, changed in ((WindowOnlyAI, "use_pattern_eval"),
                             (CoordinateOrderAI, "use_move_ordering"),
                             (NoForkDefenseAI, "use_fork_defense")):
            with self.subTest(variant=cls.__name__):
                variant = cls(1, 9, 4)
                for switch in switches:
                    self.assertEqual(getattr(variant, switch), switch != changed)
                    self.assertTrue(getattr(baseline, switch))


if __name__ == "__main__":
    unittest.main()
