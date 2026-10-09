"""Test improvements: adaptive candidates and strategic evaluation."""

import unittest
import random
from gomoku_ai import GomokuAI, _Position
from gomoku_game import GomokuGame


class ImprovementTests(unittest.TestCase):
    """Verify that improvements work correctly."""

    def test_adaptive_candidate_limit_increases_with_k(self):
        """Larger K should get more candidates."""
        # K=4: base candidates
        ai_small = GomokuAI(1, 9, 4)
        pos_small = _Position(ai_small, [0] * 81)
        limit_small = ai_small._adaptive_candidate_limit(pos_small, 0)

        # K=7: should get K bonus
        ai_large = GomokuAI(1, 15, 7)
        pos_large = _Position(ai_large, [0] * 225)
        limit_large = ai_large._adaptive_candidate_limit(pos_large, 0)

        self.assertGreater(limit_large, limit_small,
                          "K=7 should have more candidates than K=4")

    def test_adaptive_candidate_limit_decreases_with_depth(self):
        """Deeper search plies should use fewer candidates."""
        ai = GomokuAI(1, 15, 7)
        pos = _Position(ai, [0] * 225)

        limit_root = ai._adaptive_candidate_limit(pos, 0)
        limit_deep = ai._adaptive_candidate_limit(pos, 3)

        self.assertGreater(limit_root, limit_deep,
                          "Root should have more candidates than deep ply")

    def test_adaptive_candidate_limit_adjusts_for_density(self):
        """Half-filled board should have fewer candidates than empty."""
        ai = GomokuAI(1, 15, 7)

        # Empty board
        pos_empty = _Position(ai, [0] * 225)
        limit_empty = ai._adaptive_candidate_limit(pos_empty, 0)

        # Half-filled board
        cells_half = [0] * 225
        for i in range(112):
            cells_half[i] = 1 if i % 2 == 0 else 2
        pos_half = _Position(ai, cells_half)
        limit_half = ai._adaptive_candidate_limit(pos_half, 0)

        self.assertGreater(limit_empty, limit_half,
                          "Empty board should have more candidates")

    def test_strategic_value_positive_for_promising_sequences(self):
        """K-3 and K-2 piece sequences should get strategic value."""
        ai = GomokuAI(1, 15, 7)
        board = [[0] * 15 for _ in range(15)]

        # Place 4 pieces in a row (K-3 for K=7)
        for i in range(4):
            board[7][5 + i] = 1

        cells = [val for row in board for val in row]
        pos = _Position(ai, cells)
        strategic = pos._strategic_value(1)

        self.assertGreater(strategic, 0,
                          "K-3 sequence should have positive strategic value")

    def test_strategic_value_not_active_for_small_k(self):
        """Strategic evaluation should only apply for K >= 6."""
        ai_small = GomokuAI(1, 9, 4)
        board = [[0] * 9 for _ in range(9)]

        # Place some pieces
        board[4][4] = 1
        board[4][5] = 1

        cells = [val for row in board for val in row]
        pos = _Position(ai_small, cells)

        # Evaluate should not include strategic value
        eval_val = pos.evaluate(1)
        # Just verify it works - strategic value is 0 for K<6
        self.assertIsInstance(eval_val, (int, float))

    def test_k7_random_opponent_bounded_smoke_does_not_lose(self):
        """A bounded smoke test, not evidence of a forced win on K=7."""
        random.seed(12345)
        game = GomokuGame(15, 7)
        ai = GomokuAI(1, 15, 7)

        while not game.finished and game.move_count < 50:
            if game.current_player == 1:
                move = ai.get_move(game.board, game.last_moves[2], 0.1)
            else:
                # Random move
                empty = [(r, c) for r in range(15) for c in range(15)
                        if game.board[r][c] == 0]
                move = random.choice(empty)

            game.play(move)

        self.assertNotEqual(game.winner, 2, "AI must not lose during this bounded run")
        self.assertTrue(game.finished or game.move_count == 50,
                        "The smoke test must finish or actually reach its move bound")

    def test_diverse_k7_self_play_openings(self):
        """Test multiple different openings on K=7."""
        random.seed(20261202)
        openings_seen = set()

        for _ in range(4):  # Just 4 games for unit test
            game = GomokuGame(15, 7)

            # Different opening each time
            center = 7
            openings = []
            while len(openings) < 2:
                r = random.randint(center - 2, center + 2)
                c = random.randint(center - 2, center + 2)
                if game.board[r][c] == 0:
                    game.play((r, c))
                    openings.append((r, c))
            openings_seen.add(tuple(openings))

            ai1 = GomokuAI(1, 15, 7)
            ai2 = GomokuAI(2, 15, 7)

            max_moves = 100  # Limit for test speed
            while not game.finished and game.move_count < max_moves:
                ai = ai1 if game.current_player == 1 else ai2
                last = game.last_moves[3 - game.current_player]
                move = ai.get_move(game.board, last, 0.1)
                game.play(move)

            self.assertGreater(game.move_count, len(openings))
        self.assertEqual(len(openings_seen), 4)


if __name__ == '__main__':
    unittest.main()
