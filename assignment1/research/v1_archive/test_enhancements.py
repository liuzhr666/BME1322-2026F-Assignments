"""Correctness checks for search optimizations, UCT, records, and the GUI."""

import copy
import random
import tempfile
import time
import tkinter as tk
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import arena
from defensive_ai import GomokuAI as DefensiveAI
from gomoku_ai import GomokuAI, MCTSAI, _Position, _SearchTimeout, _UCTNode
from gui import GomokuApp
from records import load_record, save_record, validate_record

ROOT = Path(__file__).resolve().parent


class OptimizationTests(unittest.TestCase):
    def test_pattern_score_distinguishes_open_ends_and_blocked_corridors(self):
        ai = GomokuAI(1, 9, 5)
        position = _Position(ai, [0] * 81)
        line = tuple(range(9))
        for cell in (3, 4, 5):
            position.cells[cell] = 1
        self.assertEqual(position._line_value(line), 4 * ai.weights[3])
        position.cells[2] = 2
        self.assertEqual(position._line_value(line), ai.weights[3])
        position.cells[7] = 2  # Only four cells remain available to the run.
        self.assertEqual(position._line_value(line), 0)

    def test_incremental_patterns_and_bitboards_restore_after_undo(self):
        ai = GomokuAI(1, 9, 4)
        position = _Position(ai, [0] * 81)
        rng = random.Random(591)
        history = []
        for ply in range(20):
            cell = rng.choice(sorted(position.empty))
            player = 1 + ply % 2
            position.change(cell, player, True)
            history.append((cell, player))
            rebuilt = _Position(ai, position.cells[:])
            self.assertEqual(position.bitboards, rebuilt.bitboards)
            self.assertEqual(position.pattern_score, rebuilt.pattern_score)
            self.assertEqual(position.evaluate(1), -position.evaluate(2))
        for cell, player in reversed(history):
            position.change(cell, player, False)
        self.assertEqual(position.bitboards, [0, 0, 0])
        self.assertEqual(position.pattern_score, 0)

    def test_cached_bounds_and_uncached_search_agree(self):
        board = [[0] * 5 for _ in range(5)]
        board[2][2], board[1][1], board[2][3], board[3][2] = 1, 2, 1, 2
        ai = GomokuAI(1, 5, 4)
        ai.use_threat_search = False
        _, cells, _, _ = ai._prepare(board, 5)
        position = _Position(ai, cells)
        ai.use_transposition = False
        expected = ai._search(position, 3, -ai.mate, ai.mate, 1, 0)
        ai.use_transposition = True
        for low, high in ((expected + 1, expected + 2), (expected - 2, expected - 1)):
            ai._table.clear()
            ai._deadline = time.perf_counter() + 5
            ai._search(position, 3, low, high, 1, 0)
            self.assertEqual(ai._search(position, 3, -ai.mate, ai.mate, 1, 0), expected)
        self.assertGreater(ai.stats["tt_hits"], 0)

    def test_move_order_does_not_change_candidate_set(self):
        ai = GomokuAI(2, 15, 5)
        board = [[0] * 15 for _ in range(15)]
        board[7][7] = 1
        _, cells, _, _ = ai._prepare(board, 1)
        position = _Position(ai, cells)
        root = ai._ordered_moves(position, 2, 0)
        natural = ai._ordered_moves(position, 2, 1)
        self.assertNotIn(root[-1], natural)
        self.assertEqual(set(natural), set(ai._ordered_moves(position, 2, 1, root[-1])))
        ai.use_move_ordering = False
        self.assertEqual(set(natural), set(ai._ordered_moves(position, 2, 1)))

    def test_quiescence_forces_defense_and_restores_on_timeout(self):
        ai = GomokuAI(1, 5, 3)
        board = [[0] * 5 for _ in range(5)]
        board[0][:2] = [2, 2]
        _, cells, _, _ = ai._prepare(board, 1)
        position = _Position(ai, cells)
        before = copy.deepcopy(position.cells)
        with patch.object(ai, "_check_time", side_effect=[None, _SearchTimeout()]):
            with self.assertRaises(_SearchTimeout):
                ai._quiescence(position, -ai.mate, ai.mate, 1, 0, 4)
        self.assertEqual(position.cells, before)
        self.assertEqual(set(position.threats[2]), {2})
        self.assertEqual(position.bitboards, _Position(ai, before).bitboards)


class MCTSTests(unittest.TestCase):
    def test_uct_opponent_minimizes_root_reward(self):
        ai = MCTSAI(1, 5, 3)
        node = _UCTNode(2)
        node.visits = 20
        for cell, reward in ((0, 8.0), (1, -6.0)):
            child = _UCTNode(1)
            child.visits, child.value = 10, reward
            node.children[cell] = child
        self.assertEqual(ai._select_child(node)[0], 1)
        node.player = 1
        self.assertEqual(ai._select_child(node)[0], 0)

    def test_simulation_backpropagates_and_restores_position(self):
        ai = MCTSAI(1, 5, 3)
        board = [[0] * 5 for _ in range(5)]
        board[0][:2] = [1, 1]
        _, cells, _, _ = ai._prepare(board, 1)
        ai.stats.update(simulations=0, tree_depth=0)
        position = _Position(ai, cells)
        before = position.cells[:]
        root = _UCTNode(1)
        ai._simulate(root, position)
        self.assertEqual((root.visits, root.value), (1, 1.0))
        self.assertEqual(root.children[2].value, 1.0)
        self.assertEqual(position.cells, before)
        self.assertEqual(position.bitboards, _Position(ai, before).bitboards)

    def test_all_configurations_timing_legality_and_input_immutability(self):
        for n in range(5, 16):
            for k in range(3, n + 1):
                board = [[0] * n for _ in range(n)]
                board[n // 2][n // 2] = 1
                before = copy.deepcopy(board)
                ai = MCTSAI(2, n, k)
                move = ai.get_move(board, (n // 2, n // 2), 0.03)
                self.assertEqual(board, before)
                self.assertIsNone(arena.validate_move(move, board))
                self.assertIs(type(move), tuple)
                self.assertLess(ai.stats["elapsed"], 0.03)

    def test_search_has_simulations_and_both_agents_handle_tactics(self):
        board = [[0] * 5 for _ in range(5)]
        board[2][2] = 1
        ai = MCTSAI(2, 5, 3)
        ai.get_move(board, (2, 2), 0.1)
        self.assertGreater(ai.stats["simulations"], 5)
        self.assertGreater(ai.stats["tree_depth"], 1)
        for cls in (MCTSAI, DefensiveAI):
            for n, k in ((5, 3), (9, 4), (15, 7), (15, 15)):
                board = [[0] * n for _ in range(n)]
                board[0][:k - 1] = [2] * (k - 1)
                for player in (1, 2):
                    self.assertEqual(cls(player, n, k).get_move(board, None, 0.1), (0, k - 1))


class RecordTests(unittest.TestCase):
    def test_save_and_load_roundtrip(self):
        moves = [(0, 0), (1, 0), (0, 1), (1, 1), (0, 2)]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "对局.json"
            save_record(path, 5, 3, moves)
            data = load_record(path)
            self.assertEqual(data["moves"], [list(move) for move in moves])
            self.assertEqual(data["board_size"], 5)

    def test_invalid_record_rejected(self):
        invalid_moves = [[(0, 0), (0, 0)], [(5, 0)], [(True, 0)],
                         [(0, 0), (1, 0), (0, 1), (1, 1), (0, 2), (2, 2)]]
        for moves in invalid_moves:
            with self.assertRaises(ValueError):
                validate_record({"version": 1, "board_size": 5, "win_length": 3, "moves": moves})
        for version in (True, 2, "1"):
            with self.assertRaises(ValueError):
                validate_record({"version": version, "board_size": 5, "win_length": 3, "moves": []})


class GUITests(unittest.TestCase):
    def setUp(self):
        self.root = tk.Tk()
        self.root.withdraw()
        args = SimpleNamespace(mode="hvh", human="black", board=5, win=3, time=0.1,
                               ai_black=ROOT / "gomoku_ai.py", ai_white=ROOT / "gomoku_ai.py")
        self.app = GomokuApp(self.root, args)

    def tearDown(self):
        self.app.close()

    def click(self, row, col):
        x, y, step = self.app._metrics()
        self.app._on_click(SimpleNamespace(x=x + col * step, y=y + row * step))

    def test_mouse_moves_win_highlight_and_occupied_cell(self):
        self.click(0, 0)
        self.click(0, 0)
        self.assertEqual(len(self.app.moves), 1)
        for row, col in ((1, 0), (0, 1), (1, 1), (0, 2)):
            self.click(row, col)
        self.assertEqual(self.app.game.winner, 1)
        self.assertEqual(len(self.app.canvas.find_withtag("stone")), 5)
        self.assertEqual(len(self.app.canvas.find_withtag("win")), 1)

    def test_restart_discards_stale_ai_results(self):
        generation = self.app._generation
        self.app.new_game()
        self.app._results.put((generation, 1, (0, 0), 0.001, None))
        self.app._poll_results()
        self.assertEqual(self.app.game.move_count, 0)

    def test_human_ai_and_ai_ai_with_mcts(self):
        self.app.mode.set("人机对战")
        self.app.human.set("白棋后手")
        self.app.new_game()
        self.app._start_ai(self.app._generation)
        deadline = time.perf_counter() + 2
        while self.app.pending and time.perf_counter() < deadline:
            self.root.update()
            time.sleep(0.002)
        self.assertEqual(self.app.game.move_count, 1)
        self.assertIsNone(self.app.players[2][0])
        self.app.mode.set("机机对战")
        self.app.profile[2].set("MCTS / UCT")
        self.app.new_game()
        self.app._start_ai(self.app._generation)
        deadline = time.perf_counter() + 2
        while self.app.game.move_count < 2 and time.perf_counter() < deadline:
            self.root.update()
            time.sleep(0.002)
        self.assertGreaterEqual(self.app.game.move_count, 2)
        self.assertTrue(all(ai is not None for ai, _ in self.app.players.values()))

    def test_pause_and_replay_do_not_start_ai(self):
        self.app.toggle_pause()
        self.click(0, 0)
        self.assertEqual(self.app.game.move_count, 0)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "replay.json"
            save_record(path, 5, 3, [(0, 0), (1, 0), (0, 1)])
            self.app.load_replay(path)
            self.app.step_replay(2)
            self.assertEqual(self.app.game.move_count, 2)
            self.app.step_replay(-1)
            self.assertEqual(self.app.game.move_count, 1)
            self.app.step_replay(100)
            self.assertEqual(self.app.game.move_count, 3)
            self.assertFalse(self.app.pending)
            self.click(4, 4)
            self.assertEqual(self.app.game.move_count, 3)

    def test_illegal_ai_result_is_a_forfeit(self):
        self.app._results.put((self.app._generation, 1, (True, 0), 0.001, None))
        self.app._poll_results()
        self.assertEqual(self.app.game.winner, 2)
        self.assertEqual(self.app.game.move_count, 0)

    def test_completed_judge_call_with_scheduling_tail_is_legal(self):
        self.app.mode.set("机机对战")
        self.app.new_game()
        self.app._results.put((self.app._generation, 1, (0, 0), 0.101, None))
        self.app._poll_results()
        self.assertEqual(self.app.game.move_count, 1)
        self.assertIsNone(self.app.game.winner)

    def test_invalid_configuration_preserves_current_game(self):
        self.click(0, 0)
        self.app.win.set("100")
        with patch("gui.messagebox.showerror") as message:
            self.app.new_game()
        message.assert_called_once()
        self.assertEqual(self.app.game.move_count, 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
