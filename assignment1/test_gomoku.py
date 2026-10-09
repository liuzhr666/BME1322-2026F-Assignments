"""Rules, tactical, deadline, protocol, and CLI regression tests."""

import contextlib
import copy
import functools
import io
import random
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import arena
import main
from gomoku_ai import GomokuAI, _Position, _SearchTimeout
from gomoku_game import GomokuGame

ROOT = Path(__file__).resolve().parent


class RuleTests(unittest.TestCase):
    def test_directions_and_overlines_for_every_configuration(self):
        for n in range(5, 16):
            for k in range(3, n + 1):
                for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
                    for length in {k, min(n, k + 1)}:
                        with self.subTest(n=n, k=k, direction=(dr, dc), length=length):
                            game = GomokuGame(n, k)
                            col = n - 1 if dc == -1 else 0
                            for t in range(length):
                                game.board[t * dr][col + t * dc] = 2
                            self.assertTrue(game.check_win(0, col, 2))
                            game.board[0][col] = 0
                            self.assertFalse(game.check_win(0, col, 2))

    def test_no_wraparound_or_mixed_color_win(self):
        game = GomokuGame(5, 3)
        for row, col in ((0, 3), (0, 4), (1, 0)):
            game.board[row][col] = 1
        self.assertFalse(game.check_win(0, 4, 1))
        game.board[2] = [1, 1, 2, 1, 1]
        self.assertFalse(game.check_win(2, 1, 1))

    def test_full_game_win_and_no_moves_after_finish(self):
        game = GomokuGame(5, 3)
        for move in ((0, 0), (1, 0), (0, 1), (1, 1), (0, 2)):
            game.play(move)
        self.assertEqual(game.winner, 1)
        self.assertEqual(game.move_count, 5)
        self.assertEqual(game.last_moves[2], (1, 1))
        with self.assertRaises(ValueError):
            game.play((4, 4))

    def test_draw_and_win_on_last_empty_square(self):
        game = GomokuGame(3, 3)
        for move in ((0, 0), (0, 1), (0, 2), (1, 1), (1, 0),
                     (1, 2), (2, 1), (2, 0), (2, 2)):
            game.play(move)
        self.assertEqual(game.winner, 0)
        game = GomokuGame(3, 3)
        for move in ((0, 0), (0, 1), (0, 2), (1, 0), (1, 1),
                     (1, 2), (2, 1), (2, 0), (2, 2)):
            game.play(move)
        self.assertEqual(game.winner, 1)

    def test_invalid_moves_do_not_change_state(self):
        game = GomokuGame(5, 3)
        game.play((1, 1))
        before = copy.deepcopy(game.__dict__)
        for move in ((1, 1), (-1, 0), (5, 0), (0, True), (0.0, 1), [0, 1], (0,), None):
            with self.subTest(move=move), self.assertRaises(ValueError):
                game.play(move)
            self.assertEqual(game.__dict__, before)

    def test_rules_agree_with_course_judge(self):
        rng = random.Random(182)
        for n, k in ((5, 3), (9, 4), (15, 5), (15, 7), (15, 15)):
            for _ in range(4):
                game = GomokuGame(n, k)
                cells = [(r, c) for r in range(n) for c in range(n)]
                rng.shuffle(cells)
                for row, col in cells:
                    player = game.current_player
                    game.play((row, col))
                    expected = arena.check_win(game.board, row, col, player, k)
                    self.assertEqual(game.winner == player, expected)
                    if game.finished:
                        break


class AITests(unittest.TestCase):
    def assert_legal(self, ai, board, budget=0.03):
        before = copy.deepcopy(board)
        move, elapsed, error = arena.call_get_move(ai, board, None, budget)
        self.assertIsNone(error)
        self.assertLess(elapsed, budget)
        self.assertIs(type(move), tuple)
        self.assertTrue(all(type(value) is int for value in move))
        self.assertIsNone(arena.validate_move(move, board))
        self.assertEqual(board, before)
        return move

    def test_protocol_for_all_assignment_configurations(self):
        for n in range(5, 16):
            for k in range(3, n + 1):
                for player in (1, 2):
                    with self.subTest(n=n, k=k, player=player):
                        ai = GomokuAI(player, n, k)
                        board = [[0] * n for _ in range(n)]
                        if player == 2:
                            board[n // 2][n // 2] = 1
                        self.assert_legal(ai, board)

    def test_immediate_wins_and_blocks_in_all_directions(self):
        for n, k in ((5, 3), (9, 4), (15, 5), (15, 7), (15, 15)):
            for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
                for player in (1, 2):
                    col = n - 1 if dc == -1 else 0
                    board = [[0] * n for _ in range(n)]
                    for t in range(k - 1):
                        board[t * dr][col + t * dc] = player
                    target = ((k - 1) * dr, col + (k - 1) * dc)
                    for mover in (1, 2):
                        with self.subTest(n=n, k=k, player=player, mover=mover, dr=dr, dc=dc):
                            self.assertEqual(GomokuAI(mover, n, k).get_move(board, None, 0.1), target)

    def test_gap_win_and_win_before_defense(self):
        board = [[0] * 9 for _ in range(9)]
        board[0][:4] = [1, 1, 0, 1]
        board[8][:4] = [2, 2, 2, 0]
        self.assertEqual(GomokuAI(1, 9, 4).get_move(board, (8, 2), 0.1), (0, 2))

    def test_double_threat_is_a_legal_loss_and_single_empty_is_legal(self):
        board = [[0] * 5 for _ in range(5)]
        board[2][1:3] = [2, 2]
        self.assertIn(self.assert_legal(GomokuAI(1, 5, 3), board), ((2, 0), (2, 3)))
        board = [[1, 2, 1], [1, 2, 2], [2, 1, 0]]
        self.assertEqual(self.assert_legal(GomokuAI(1, 3, 3), board), (2, 2))

    def test_search_builds_a_fork(self):
        board = [[0] * 7 for _ in range(7)]
        board[3][3] = 1
        board[0][0] = 2
        ai = GomokuAI(1, 7, 3)
        move = ai.get_move(board, (0, 0), 0.2)
        board[move[0]][move[1]] = 1
        winning = []
        for row in range(7):
            for col in range(7):
                if board[row][col] == 0:
                    board[row][col] = 1
                    if arena.check_win(board, row, col, 1, 3):
                        winning.append((row, col))
                    board[row][col] = 0
        self.assertGreaterEqual(len(winning), 2)
        self.assertGreater(ai.stats["nodes"], 0)

    def test_search_agrees_with_exhaustive_small_board_oracle(self):
        lines = ((0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6),
                 (1, 4, 7), (2, 5, 8), (0, 4, 8), (2, 4, 6))

        @functools.lru_cache(None)
        def solve(state, player):
            if any(all(state[cell] == 3 - player for cell in line) for line in lines):
                return -1
            if 0 not in state:
                return 0
            values = []
            for cell, value in enumerate(state):
                if value == 0:
                    child = state[:cell] + (player,) + state[cell + 1:]
                    values.append(-solve(child, 3 - player))
            return max(values)

        rng = random.Random(3003)
        tested = 0
        while tested < 30:
            game = GomokuGame(3, 3)
            cells = [(r, c) for r in range(3) for c in range(3)]
            rng.shuffle(cells)
            for move in cells[:rng.choice((4, 5, 6))]:
                game.play(move)
                if game.finished:
                    break
            if game.finished:
                continue
            player = game.current_player
            state = tuple(value for row in game.board for value in row)
            ai = GomokuAI(player, 3, 3)
            ai.max_depth = 9
            row, col = ai.get_move(game.board, game.last_moves[3 - player], 0.3)
            cell = row * 3 + col
            child = state[:cell] + (player,) + state[cell + 1:]
            self.assertEqual(-solve(child, 3 - player), solve(state, player), state)
            tested += 1

    def test_direct_call_does_not_mutate_input_and_repeated_calls_work(self):
        game = GomokuGame(9, 4)
        ai = GomokuAI(1, 9, 4)
        rng = random.Random(41)
        for _ in range(6):
            before = copy.deepcopy(game.board)
            move = ai.get_move(game.board, game.last_moves[2], 0.02)
            self.assertEqual(game.board, before)
            game.play(move)
            if game.finished:
                break
            empties = [(r, c) for r in range(9) for c in range(9) if game.board[r][c] == 0]
            game.play(rng.choice(empties))
            if game.finished:
                break

    def test_tiny_budget_fallback_and_invalid_inputs(self):
        ai = GomokuAI(2, 15, 5)
        board = [[0] * 15 for _ in range(15)]
        board[7][7] = 1
        before = time.perf_counter()
        move = ai.get_move(board, (7, 7), 0.001)
        self.assertLess(time.perf_counter() - before, 0.01)
        self.assertIsNone(arena.validate_move(move, board))
        self.assertEqual(ai.stats["reason"], "short budget")
        for budget in (0, -1, float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                ai.get_move(board, None, budget)
        for bad in ([], [[0]], [[3] * 15 for _ in range(15)], [[1] * 15 for _ in range(15)]):
            with self.assertRaises(ValueError):
                ai.get_move(bad, None, 1)

    def test_incremental_evaluation_matches_independent_scan(self):
        rng = random.Random(913)
        ai = GomokuAI(1, 9, 4)
        position = _Position(ai, [0] * 81)

        def check():
            score = 0
            for window in ai.windows:
                values = [position.cells[cell] for cell in window]
                if 1 not in values or 2 not in values:
                    score += ai.weights[values.count(1)] - ai.weights[values.count(2)]
            self.assertEqual(position.score, score)
            for player in (1, 2):
                threats = set()
                for cell in position.empty:
                    board = [position.cells[r * 9:(r + 1) * 9] for r in range(9)]
                    r, c = divmod(cell, 9)
                    board[r][c] = player
                    if arena.check_win(board, r, c, player, 4):
                        threats.add(cell)
                self.assertEqual(set(position.threats[player]), threats)

        history = []
        for turn in range(26):
            cell = rng.choice(sorted(position.empty))
            player = 1 + turn % 2
            position.change(cell, player, True)
            history.append((cell, player))
            check()
        for cell, player in reversed(history):
            position.change(cell, player, False)
            check()
        self.assertEqual(position.score, 0)
        self.assertEqual(position.near, [0] * 81)

    def test_interrupted_depth_preserves_last_completed_choice(self):
        ai = GomokuAI(2, 5, 3)
        board = [[0] * 5 for _ in range(5)]
        board[2][2] = 1
        with patch.object(ai, "_search_root", side_effect=[(12, 0), _SearchTimeout()]):
            self.assertEqual(ai.get_move(board, (2, 2), 0.2), (0, 0))
        self.assertEqual(ai.stats["depth"], 1)

    def test_ai_file_loads_in_isolation(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "gomoku_ai.py"
            target.write_bytes((ROOT / "gomoku_ai.py").read_bytes())
            result = subprocess.run(
                [sys.executable, "-I", "-c",
                 "import importlib.util,sys; "
                 "s=importlib.util.spec_from_file_location('isolated_ai',sys.argv[1]); "
                 "m=importlib.util.module_from_spec(s); s.loader.exec_module(m); "
                 "assert m.GomokuAI(1,5,3).get_move([[0]*5 for _ in range(5)],None,1)==(2,2)",
                 str(target)], capture_output=True, text=True, timeout=10,
            )
            self.assertEqual(result.returncode, 0, result.stderr)


class CLITests(unittest.TestCase):
    def run_main(self, args, answers=()):
        output = io.StringIO()
        with patch("builtins.input", side_effect=answers), contextlib.redirect_stdout(output):
            code = main.main(args)
        return code, output.getvalue()

    def test_human_human_with_invalid_input(self):
        code, output = self.run_main(
            ["--mode", "hvh", "--board", "5", "--win", "3"],
            ["oops", "-1 0", "0 0", "0 0", "1 0", "0 1", "1 1", "0 2"],
        )
        self.assertEqual(code, 0)
        self.assertIn("Invalid move", output)
        self.assertIn("Winner: Black X", output)

    def test_human_ai_both_colors_and_quit(self):
        for color in ("black", "white"):
            code, output = self.run_main(
                ["--mode", "hva", "--board", "5", "--win", "3", "--human", color],
                ["q"],
            )
            self.assertEqual(code, 0)
            self.assertIn("Game cancelled", output)
            if color == "white":
                self.assertIn("WindowSearchV2) ->", output)

    def test_ai_ai_external_file(self):
        code, output = self.run_main([
            "--mode", "ava", "--board", "5", "--win", "3", "--time", "0.05",
            "--ai-white", str(ROOT / "random_ai.py"), "--quiet",
        ])
        self.assertEqual(code, 0)
        self.assertIn("Winner:", output)

    def test_cli_accepts_completed_judge_call_with_scheduling_tail(self):
        moves = ((0, 0), (1, 0), (0, 1), (1, 1), (0, 2))
        with patch.object(main, "load_ai", return_value=(lambda *args: object(), "FakeAI")):
            with patch.object(main, "call_get_move",
                              side_effect=[(move, 0.101, None) for move in moves]):
                code, output = self.run_main([
                    "--mode", "ava", "--board", "3", "--win", "3",
                    "--time", "0.1", "--quiet",
                ])
        self.assertEqual(code, 0)
        self.assertIn("Winner: Black X", output)

    def test_external_ai_forfeits_for_bad_move_exception_and_timeout(self):
        bodies = ["return (True, 0)", "raise RuntimeError('test failure')",
                  "import time; time.sleep(0.08); return (0, 0)"]
        for body in bodies:
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "bad_ai.py"
                path.write_text(
                    "class GomokuAI:\n"
                    "    def __init__(self, *args): pass\n"
                    f"    def get_move(self, *args): {body}\n", encoding="utf-8",
                )
                code, output = self.run_main([
                    "--mode", "ava", "--board", "5", "--win", "3", "--time", "0.03",
                    "--ai-black", str(path), "--quiet",
                ])
                self.assertEqual(code, 1)
                self.assertIn("forfeits", output)


if __name__ == "__main__":
    unittest.main(verbosity=2)
