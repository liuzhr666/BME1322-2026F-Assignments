"""Explicit bounded smoke assertions; no claim that K=7 random play must lose."""

import random
import unittest
from types import SimpleNamespace

from gomoku_ai import GomokuAI
from gomoku_game import GomokuGame


class K7SmokeTests(unittest.TestCase):
    def assert_k7_smoke(self, game):
        self.assertGreater(game.move_count, 0)
        self.assertLessEqual(game.move_count, 50)
        self.assertIn(game.winner, (None, 1), "AI lost during the bounded smoke test")
        if not game.finished:
            self.assertEqual(game.move_count, 50, "unfinished smoke run stopped too early")

    def test_k7_first_50_legal_plies_do_not_lose_to_seeded_random(self):
        rng = random.Random(12345)
        game = GomokuGame(15, 7)
        ai = GomokuAI(1, 15, 7)
        while not game.finished and game.move_count < 50:
            before = [row[:] for row in game.board]
            if game.current_player == 1:
                move = ai.get_move(game.board, game.last_moves[2], 0.1)
                self.assertEqual(game.board, before)
                self.assertIs(type(move), tuple)
                self.assertEqual(len(move), 2)
                self.assertTrue(all(type(value) is int for value in move))
            else:
                move = rng.choice([(r, c) for r, row in enumerate(game.board)
                                   for c, cell in enumerate(row) if cell == 0])
            game.play(move)
        self.assert_k7_smoke(game)

    def test_smoke_assertion_accepts_only_win_or_full_bounded_ongoing_run(self):
        for winner, count, finished in ((None, 50, False), (1, 49, True)):
            with self.subTest(winner=winner):
                self.assert_k7_smoke(SimpleNamespace(winner=winner, move_count=count, finished=finished))

    def test_smoke_assertion_rejects_losses_empty_or_early_stopped_runs(self):
        for winner, count, finished in ((2, 30, True), (None, 0, False), (None, 49, False)):
            with self.subTest(winner=winner, count=count), self.assertRaises(AssertionError):
                self.assert_k7_smoke(SimpleNamespace(winner=winner, move_count=count, finished=finished))


if __name__ == "__main__":
    unittest.main(verbosity=2)
