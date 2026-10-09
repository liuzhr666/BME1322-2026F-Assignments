"""Correctness checks for the isolated Principal Variation Search experiment."""

import time
import unittest
import random

from gomoku_ai import GomokuAI as AlphaBetaAI, _Position
from gomoku_game import GomokuGame
from pvs_ai import GomokuAI as PVSAI


class PVSTests(unittest.TestCase):
    def test_fixed_depth_value_matches_alpha_beta(self):
        board = [[0] * 7 for _ in range(7)]
        for row, col, player in (
            (3, 3, 1), (2, 3, 2), (3, 4, 1), (2, 4, 2), (4, 3, 1), (1, 3, 2)
        ):
            board[row][col] = player

        results = []
        for ai_type in (AlphaBetaAI, PVSAI):
            ai = ai_type(1, 7, 4)
            ai.use_threat_search = False
            _, cells, _, fallback = ai._prepare(board, 5)
            position = _Position(ai, cells)
            ai._deadline = time.perf_counter() + 5
            score, move = ai._search_root(position, 3, fallback)
            results.append((score, move))

        self.assertEqual(results[0][0], results[1][0])
        self.assertTrue(0 <= results[1][1] < 49)

    def test_quiet_positions_match_and_restore_state(self):
        rng = random.Random(20260929)
        for n, k, depth in ((7, 4, 2), (7, 5, 2), (9, 4, 2), (9, 5, 2)):
            for _ in range(4):
                while True:
                    game = GomokuGame(n, k)
                    center = n // 2
                    choices = [
                        (row, col)
                        for row in range(max(0, center - 3), min(n, center + 4))
                        for col in range(max(0, center - 3), min(n, center + 4))
                    ]
                    for move in rng.sample(choices, 6):
                        game.play(move)
                        if game.finished:
                            break
                    if not game.finished:
                        break

                board = game.board
                results = []
                for ai_type in (AlphaBetaAI, PVSAI):
                    ai = ai_type(game.current_player, n, k)
                    ai.use_threat_search = False
                    ai.iterative_deepening = False
                    _, cells, _, fallback = ai._prepare(board, 5)
                    position = _Position(ai, cells)
                    before = (tuple(position.cells), tuple(position.bitboards),
                              tuple(sorted(position.empty)))
                    ai._deadline = time.perf_counter() + 5
                    score, move = ai._search_root(position, depth, fallback)
                    after = (tuple(position.cells), tuple(position.bitboards),
                             tuple(sorted(position.empty)))
                    self.assertEqual(after, before)
                    results.append((score, move))
                self.assertEqual(results[0], results[1])


if __name__ == "__main__":
    unittest.main()
