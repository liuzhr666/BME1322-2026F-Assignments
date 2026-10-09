"""Candidate-specific source, state, protocol, real-Tk and audit regressions."""

import ast
import copy
import inspect
import json
import random
import textwrap
import time
import tkinter as tk
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import arena
import gomoku_ai
import gomoku_ai_v2 as v2
from gui import GomokuApp
from research.snapshot_undo import SnapshotPosition
from research.study_forks import digest
from research.study_v2 import ROOT, fixed_search, signature, summarize_fixed
from research.verify_v2 import verify_fixed


class CandidateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        plan = json.loads((ROOT / "research/results_extension/plan.json").read_text(encoding="utf-8"))
        cls.cases = [c for c in plan["cases"] if c["cohort"] == "validation"]

    def test_whole_module_diff_is_name_new_class_and_public_constructor_only(self):
        original = ast.parse(inspect.getsource(gomoku_ai))
        candidate = ast.parse(inspect.getsource(v2))
        candidate.body = [node for node in candidate.body
                          if not isinstance(node, ast.ClassDef) or node.name != "_SnapshotPosition"]
        for node in candidate.body:
            if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "NAME"
                                                   for t in node.targets):
                node.value = ast.Constant("WindowSearch")
            if isinstance(node, ast.ClassDef) and node.name == "GomokuAI":
                for method in node.body:
                    if isinstance(method, ast.FunctionDef) and method.name == "get_move":
                        for name in ast.walk(method):
                            if isinstance(name, ast.Name) and name.id == "_SnapshotPosition":
                                name.id = "_Position"
        self.assertEqual(ast.dump(original, include_attributes=False),
                         ast.dump(candidate, include_attributes=False))

    def test_snapshot_class_is_exact_research_implementation(self):
        trees = [ast.parse(textwrap.dedent(inspect.getsource(cls)))
                 for cls in (SnapshotPosition, v2._SnapshotPosition)]
        trees[1].body[0].name = "SnapshotPosition"
        self.assertEqual(ast.dump(trees[0], include_attributes=False),
                         ast.dump(trees[1], include_attributes=False))

    def test_all_88_configurations_restore_full_state_and_object_identity(self):
        rng = random.Random(930)
        for n in range(5, 16):
            for k in range(3, n + 1):
                a = gomoku_ai._Position(gomoku_ai.GomokuAI(1, n, k), [0] * (n * n))
                b = v2._SnapshotPosition(v2.GomokuAI(1, n, k), [0] * (n * n))
                initial = signature(a)
                objects = [b.cells, b.empty, *b.counts, b.masks, *b.threats,
                           *b.forcing_windows, b.priorities, b.near, b.bitboards,
                           b.line_scores, b.strategic_line_scores]
                history = [(cell, 1 + i % 2)
                           for i, cell in enumerate(rng.sample(range(n * n), 14))]
                for placing, moves in ((True, history), (False, reversed(history))):
                    for cell, player in moves:
                        self.assertEqual(a.change(cell, player, placing),
                                         b.change(cell, player, placing), (n, k, placing))
                        self.assertEqual(signature(a), signature(b), (n, k, placing))
                self.assertEqual(initial, signature(b))
                self.assertFalse(b._undo_stack)
                restored = [b.cells, b.empty, *b.counts, b.masks, *b.threats,
                            *b.forcing_windows, b.priorities, b.near, b.bitboards,
                            b.line_scores, b.strategic_line_scores]
                self.assertTrue(all(x is y for x, y in zip(objects, restored)))

    def test_all_88_configs_both_colors_stock_watchdog_and_read_only_input(self):
        for n in range(5, 16):
            for k in range(3, n + 1):
                for player in (1, 2):
                    board = [[0] * n for _ in range(n)]
                    board[n // 2][n // 2], board[0][0] = 1, 2
                    last = (0, 0)
                    if player == 2:
                        board[n - 1][n - 1], last = 1, (n - 1, n - 1)
                    before = copy.deepcopy(board)
                    ai = v2.GomokuAI(player, n, k)
                    move, elapsed, error = arena.call_get_move(ai, board, last, .05)
                    self.assertIsNone(error, (n, k, player, elapsed))
                    self.assertLessEqual(elapsed, .05, (n, k, player))
                    self.assertIs(type(move), tuple)
                    self.assertTrue(all(type(i) is int for i in move))
                    self.assertIsNone(arena.validate_move(move, board))
                    self.assertEqual(board, before)
                    # The judge copies its input, so separately check the actual public input.
                    direct = ai.get_move(board, last, .001)
                    self.assertIsNone(arena.validate_move(direct, board))
                    self.assertEqual(board, before)

    def test_immediate_win_and_unique_block_in_all_88_configs(self):
        for n in range(5, 16):
            for k in range(3, n + 1):
                for player in (1, 2):
                    for owner in (player, 3 - player):
                        board = [[0] * n for _ in range(n)]
                        board[n // 2][:k - 1] = [owner] * (k - 1)
                        before = copy.deepcopy(board)
                        ai = v2.GomokuAI(player, n, k)
                        move = ai.get_move(board, None, 1.)
                        self.assertEqual(move, (n // 2, k - 1), (n, k, player, owner))
                        self.assertEqual(board, before)
                        self.assertEqual(ai.stats["reason"],
                                         "immediate win" if owner == player else "forced block")

    def test_all_64_validation_roots_match_fixed_trees_and_caches(self):
        for case in self.cases:
            for depth in (2, 3):
                a, b = (fixed_search(case, variant, depth) for variant in ("v1", "v2"))
                excluded = {"elapsed_s", "peak_undo_depth", "peak_traced_bytes", "process_at_search_end"}
                self.assertEqual({k: v for k, v in a.items() if k not in excluded},
                                 {k: v for k, v in b.items() if k not in excluded},
                                 (case["id"], depth))

    def test_public_search_uses_snapshot_and_cleans_stack_on_timeout(self):
        case = next(c for c in self.cases if c["N"] == 15 and c["family"] == "none")
        saved = []

        class Capture(v2._SnapshotPosition):
            def __init__(self, ai, cells):
                super().__init__(ai, cells)
                saved.append((self, signature(self)))

        ai = v2.GomokuAI(case["player"], 15, 5)
        calls = 0

        def cancel():
            nonlocal calls
            calls += 1
            if calls == 25:
                raise v2._SearchTimeout()

        board = copy.deepcopy(case["board"])
        with patch.object(v2, "_SnapshotPosition", Capture), \
             patch.object(ai, "_check_time", side_effect=cancel):
            move = ai.get_move(board, tuple(case["opening"][-1]), 5.)
        self.assertIsNone(arena.validate_move(move, board))
        self.assertEqual(board, case["board"])
        self.assertEqual(len(saved), 1)
        position, before = saved[0]
        self.assertEqual(signature(position), before)
        self.assertFalse(position._undo_stack)
        self.assertGreater(position.peak_undo_depth, 0)

    def test_lifo_mismatch_and_empty_undo_do_not_mutate(self):
        p = v2._SnapshotPosition(v2.GomokuAI(1, 7, 6), [0] * 49)
        for first in (True, False):
            if not first:
                p.change(24, 1, True)
                p.change(25, 2, True)
            before, stack = signature(p), p._undo_stack[:]
            with self.assertRaisesRegex(ValueError, "LIFO"):
                p.change(24, 1, False)
            self.assertEqual(signature(p), before)
            self.assertEqual(p._undo_stack, stack)

    def test_undo_large_k_never_recomputes_scores_or_threats(self):
        p = v2._SnapshotPosition(v2.GomokuAI(1, 15, 7), [0] * 225)
        before = signature(p)
        p.change(112, 1, True)
        with patch.object(p, "_line_value", side_effect=AssertionError("line recomputed")), \
             patch.object(p, "_strategic_line_value", side_effect=AssertionError("strategy recomputed")), \
             patch.object(p, "_update_threat", side_effect=AssertionError("threat recomputed")):
            p.change(112, 1, False)
        self.assertEqual(signature(p), before)

    def test_invalid_protocol_inputs_and_full_board_keep_v1_behavior(self):
        board = [[0] * 5 for _ in range(5)]
        for bad in (0., -1., float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                v2.GomokuAI(1, 5, 3).get_move(board, None, bad)
        for invalid in ([[0]], [[1] * 5 for _ in range(5)], [[True] * 5 for _ in range(5)]):
            with self.assertRaises(ValueError):
                v2.GomokuAI(1, 5, 3).get_move(invalid, None, .1)

    def test_mcts_does_not_use_snapshot(self):
        board = [[0] * 5 for _ in range(5)]
        board[2][2] = 1
        with patch.object(v2, "_SnapshotPosition", side_effect=AssertionError("MCTS changed")):
            move = v2.MCTSAI(2, 5, 3).get_move(board, (2, 2), .05)
        self.assertIsNone(arena.validate_move(move, board))

    def test_real_tk_external_candidate_plays_both_colors(self):
        for color in (1, 2):
            root = tk.Tk()
            root.withdraw()
            args = SimpleNamespace(
                mode="ava", human="black", board=5, win=3, time=.05,
                ai_black=ROOT / ("gomoku_ai_v2.py" if color == 1 else "random_ai.py"),
                ai_white=ROOT / ("gomoku_ai_v2.py" if color == 2 else "random_ai.py"),
            )
            app = None
            try:
                app = GomokuApp(root, args)
                self.assertEqual(app.players[color][1], "WindowSearchV2（gomoku_ai_v2.py）")
                deadline = time.perf_counter() + 15
                while not app.game.finished and time.perf_counter() < deadline:
                    root.update()
                    time.sleep(.005)
                self.assertTrue(app.game.finished)
                self.assertIsNone(app._forfeit_reason)
                self.assertGreater(len(app.moves), 0)
                self.assertEqual(len(app.moves), len(set(app.moves)))
            finally:
                if app:
                    app.close()
                else:
                    root.destroy()


class CandidateAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        board = [[0] * 5 for _ in range(5)]
        board[2][2], board[0][0] = 1, 2
        case = {"id": "audit", "N": 5, "K": 3, "player": 1, "board": board,
                "cohort": "fixture", "family": "center_two"}
        cls.plan = {"cases": [case], "depths": [2], "fixed_repeats": 1}
        records = [{"case": "audit", "depth": 2, "repeat": 0, "variant": v, "order": i,
                    **fixed_search(case, v, 2)} for i, v in enumerate(("v1", "v2"))]
        cls.data = {"plan_sha256": digest(cls.plan), "complete": True, "records": records,
                    "summary": summarize_fixed(cls.plan, records)}

    def test_valid_fixed_evidence_passes(self):
        _, result = verify_fixed(self.plan, self.data)
        self.assertEqual(result["equal_tree_pairs"], 1)
        self.assertEqual(result["independently_reexecuted_trees"], 2)

    def test_duplicate_missing_or_changed_order_rejected(self):
        for kind in ("duplicate", "missing", "order"):
            data = copy.deepcopy(self.data)
            if kind == "duplicate":
                data["records"].append(data["records"][0])
            elif kind == "missing":
                data["records"].pop()
            else:
                data["records"][1]["order"] = 0
            with self.assertRaises(ValueError):
                verify_fixed(self.plan, data, recheck=False)

    def test_synced_both_scores_still_fail_independent_tree_reexecution(self):
        data = copy.deepcopy(self.data)
        for row in data["records"]:
            row["score"] += 1
        data["summary"] = summarize_fixed(self.plan, data["records"])
        with self.assertRaisesRegex(ValueError, "independent tree"):
            verify_fixed(self.plan, data)

    def test_forged_root_or_unrestored_stack_rejected(self):
        for field, value in (("undo_stack_empty", False), ("before_sha256", "forged")):
            data = copy.deepcopy(self.data)
            for row in data["records"]:
                row[field] = value
                if field == "before_sha256":
                    row["after_sha256"] = value
            with self.assertRaises(ValueError):
                verify_fixed(self.plan, data, recheck=False)

    def test_changed_timing_summary_rejected(self):
        data = copy.deepcopy(self.data)
        data["summary"][0]["geomean_paired_ratio"] = 0.
        with self.assertRaisesRegex(ValueError, "summary"):
            verify_fixed(self.plan, data, recheck=False)


if __name__ == "__main__":
    unittest.main()
