"""Independent tactical and incremental-state checks for the final optimizations."""

import copy
import random
import unittest
from unittest.mock import patch

import arena
from gomoku_ai import GomokuAI, _Position, _SearchTimeout


def winning_squares(board, player, k):
    wins = set()
    n = len(board)
    for row in range(n):
        for col in range(n):
            if board[row][col]:
                continue
            board[row][col] = player
            if arena.check_win(board, row, col, player, k):
                wins.add(row * n + col)
            board[row][col] = 0
    return wins


class SearchQualityTests(unittest.TestCase):
    def test_large_k_strategic_score_is_symmetric_and_incremental(self):
        ai = GomokuAI(1, 15, 7)
        cells = [0] * 225
        for cell in (105, 106, 107, 108):
            cells[cell] = 1
        cells[115] = 2
        state = _Position(ai, cells)
        self.assertEqual(state.strategic_score, 40)
        self.assertEqual(state.evaluate(1), -state.evaluate(2))
        self.assertEqual(state._strategic_value(1), -state._strategic_value(2))

        before = (state.strategic_score, state.strategic_line_scores[:])
        state.change(110, 2, True)
        rebuilt = _Position(ai, state.cells[:])
        self.assertEqual(state.strategic_score, rebuilt.strategic_score)
        self.assertEqual(state.strategic_line_scores, rebuilt.strategic_line_scores)
        state.change(110, 2, False)
        self.assertEqual(
            (state.strategic_score, state.strategic_line_scores), before
        )

    def test_large_k_corridor_threshold_and_undo(self):
        ai = GomokuAI(1, 15, 7)
        cells = [0] * 225
        for col in range(5):
            cells[7 * 15 + col] = 1
        for col in (0, 2, 4, 6, 8):
            cells[14 * 15 + col] = 2
        state = _Position(ai, cells)
        before = copy.deepcopy({key: value for key, value in state.__dict__.items() if key != "ai"})
        self.assertEqual((state.score, state.pattern_score, state.strategic_score),
                         (3500, 4121, 0))
        state.change(7 * 15 + 14, 1, True)
        self.assertEqual((state.score, state.pattern_score, state.strategic_score),
                         (3510, 4128, -80))
        self.assertEqual(state.evaluate(1), 7558)
        state.change(7 * 15 + 14, 1, False)
        self.assertEqual({key: value for key, value in state.__dict__.items() if key != "ai"}, before)

    def test_fork_switch_also_controls_offensive_shortcuts(self):
        board = [[0] * 7 for _ in range(7)]
        board[3][2] = board[3][3] = 1
        board[0][0] = board[6][6] = 2
        results = []
        for enabled in (True, False):
            ai = GomokuAI(1, 7, 4)
            ai.use_fork_defense = enabled
            _, cells, _, _ = ai._prepare(board, 5)
            state = _Position(ai, cells)
            attacks = ai._forcing_targets(state, 1)
            self.assertIsNone(ai._fork_defenses(state, 1, attacks))
            candidates = ai._ordered_moves(state, 1, 0)
            score = ai._quiescence(state, -ai.mate, ai.mate, 1, 0, 4)
            self.assertEqual(score, ai.mate - 3)
            results.append((len(candidates), ai.stats["q_nodes"]))
        self.assertEqual(results, [(2, 1), (31, 15)])

    def test_incremental_ordering_matches_reference_after_moves_and_undo(self):
        rng = random.Random(7031)
        for n, k in ((5, 3), (9, 4), (15, 5), (15, 7), (15, 15)):
            ai = GomokuAI(1, n, k)
            state = _Position(ai, [0] * (n * n))
            history = []
            for ply in range(24):
                cell = rng.choice(sorted(state.empty))
                player = 1 + ply % 2
                state.change(cell, player, True)
                history.append((cell, player))
                for square in state.empty:
                    reference = 0
                    for window in ai.windows:
                        if square not in window:
                            continue
                        black = sum(state.cells[c] == 1 for c in window)
                        white = sum(state.cells[c] == 2 for c in window)
                        if white == 0:
                            reference += ai.weights[black + 1] - ai.weights[black]
                        if black == 0:
                            reference += ai.weights[white + 1] - ai.weights[white]
                    self.assertEqual(state.priorities[square], reference)
            for cell, player in reversed(history):
                state.change(cell, player, False)
                rebuilt = _Position(ai, state.cells[:])
                self.assertEqual(state.priorities, rebuilt.priorities)
                self.assertEqual(state.forcing_windows, rebuilt.forcing_windows)

    def test_forcing_targets_match_independent_rule_engine(self):
        rng = random.Random(2944)
        for n, k in ((5, 3), (5, 4), (7, 5)):
            checked = 0
            while checked < 4:
                board = [[0] * n for _ in range(n)]
                for ply, cell in enumerate(rng.sample(range(n * n), 2 * k)):
                    board[cell // n][cell % n] = 1 + ply % 2
                if winning_squares(board, 1, k) or winning_squares(board, 2, k):
                    continue
                ai = GomokuAI(1, n, k)
                state = _Position(ai, [v for row in board for v in row])
                for player in (1, 2):
                    actual = ai._forcing_targets(state, player)
                    expected = {}
                    for cell in state.empty:
                        r, c = divmod(cell, n)
                        board[r][c] = player
                        targets = winning_squares(board, player, k)
                        board[r][c] = 0
                        if targets:
                            expected[cell] = sum(1 << target for target in targets)
                    self.assertEqual(actual, expected)
                checked += 1

    def test_duplicate_windows_are_one_target_not_a_fork(self):
        ai = GomokuAI(1, 7, 5)
        cells = [0] * 49
        for cell in (0, 1, 4, 5):
            cells[cell] = 1
        targets = ai._forcing_targets(_Position(ai, cells), 1)
        self.assertEqual(targets[2], 1 << 3)
        self.assertEqual(targets[3], 1 << 2)

    def test_fork_defenses_match_exhaustive_one_move_defense(self):
        n, k = 5, 4
        board = [[0] * n for _ in range(n)]
        board[2][1:3] = [1, 1]
        board[0][0] = board[4][4] = 2
        ai = GomokuAI(2, n, k)
        state = _Position(ai, [v for row in board for v in row])
        defenses = ai._fork_defenses(state, 2, ai._forcing_targets(state, 2))
        self.assertIsNotNone(defenses)
        expected = set()
        for cell in state.empty:
            r, c = divmod(cell, n)
            board[r][c] = 2
            safe = True
            for reply in state.empty - {cell}:
                rr, cc = divmod(reply, n)
                board[rr][cc] = 1
                safe &= len(winning_squares(board, 1, k)) < 2
                board[rr][cc] = 0
            if safe or winning_squares(board, 2, k):
                expected.add(cell)
            board[r][c] = 0
        self.assertEqual(defenses, expected)

    def test_prospective_fork_defense_in_all_rotations(self):
        board = [[0] * 7 for _ in range(7)]
        board[3][2:4] = [1, 1]
        board[0][0] = board[6][6] = 2
        for _ in range(4):
            ai = GomokuAI(2, 7, 4)
            move = ai.get_move(board, None, 0.1)
            board[move[0]][move[1]] = 2
            for r in range(7):
                for c in range(7):
                    if board[r][c]:
                        continue
                    board[r][c] = 1
                    self.assertLess(len(winning_squares(board, 1, 4)), 2)
                    board[r][c] = 0
            board[move[0]][move[1]] = 0
            board = [list(row) for row in zip(*board[::-1])]

    def test_line_cache_preserves_exact_scores(self):
        rng = random.Random(30303)
        for n, k in ((5, 3), (9, 4), (15, 5), (15, 15)):
            ai = GomokuAI(1, n, k)
            for _ in range(6):
                cells = rng.choices((0, 1, 2), weights=(5, 2, 2), k=n * n)
                cached = _Position(ai, cells).pattern_score
                ai.use_line_cache = False
                expected = _Position(ai, cells).pattern_score
                ai.use_line_cache = True
                self.assertEqual(cached, expected)
                self.assertEqual(_Position(ai, cells).pattern_score, expected)

    def test_timeout_restores_all_incremental_state(self):
        ai = GomokuAI(1, 9, 5)
        board = [[0] * 9 for _ in range(9)]
        board[4][4], board[3][4], board[4][3], board[5][4] = 1, 2, 1, 2
        _, cells, _, best = ai._prepare(board, 1)
        state = _Position(ai, cells)
        original = copy.deepcopy({k: v for k, v in state.__dict__.items() if k != "ai"})
        with patch.object(ai, "_check_time", side_effect=[None] * 8 + [_SearchTimeout()]):
            with self.assertRaises(_SearchTimeout):
                ai._search_root(state, 4, best)
        self.assertEqual({k: v for k, v in state.__dict__.items() if k != "ai"}, original)


if __name__ == "__main__":
    unittest.main()
