"""Full state, tree, interface and cancellation checks for snapshot undo."""

import ast
import copy
import inspect
import json
import random
import textwrap
import unittest
from pathlib import Path
from unittest.mock import patch

from benchmark_pvs import state_signature
from gomoku_ai import GomokuAI, _Position, _SearchTimeout
from research.balanced_positions import make_cases
from research.snapshot_undo import SnapshotAI, SnapshotPosition, VARIANTS


def search(cls, case, depth, options=None):
    ai = cls(case["player"], case["N"], case["K"])
    for name, value in (options or {}).items():
        setattr(ai, name, value)
    _, cells, _, fallback = ai._prepare(case["board"], 30.)
    position = getattr(ai, "position_class", _Position)(ai, cells)
    before = state_signature(position)
    candidates = ai._ordered_moves(position, ai.player_id, 0)
    result = ai._search_root(position, depth, fallback)
    if state_signature(position) != before or getattr(position, "_undo_stack", []):
        raise AssertionError("search did not restore every incremental field")
    return candidates, result, ai.stats, ai._table, ai._line_cache


class SnapshotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parent / "results_balanced" / "plan.json"
        cls.cases = json.loads(path.read_text(encoding="utf-8"))["cases"]
        cls.fresh, _ = make_cases(402609301, 1)

    def test_public_search_source_differs_only_in_position_constructor(self):
        class Normalize(ast.NodeTransformer):
            def visit_Name(self, node):
                # Official v2 uses the localized snapshot constructor.
                if node.id in ("SnapshotPosition", "_SnapshotPosition"):
                    node.id = "_Position"
                return node

        trees = []
        for cls in (GomokuAI, SnapshotAI):
            tree = ast.parse(textwrap.dedent(inspect.getsource(cls.get_move)))
            body = tree.body[0].body
            if isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
                body.pop(0)
            trees.append(ast.dump(Normalize().visit(tree), include_attributes=False))
        self.assertEqual(*trees)

    def test_every_incremental_transition_matches_in_all_88_configurations(self):
        rng = random.Random(730)
        for n in range(5, 16):
            for k in range(3, n + 1):
                cells = [0] * (n * n)
                for i, cell in enumerate(rng.sample(range(n * n), 6)):
                    cells[cell] = 1 + i % 2
                a = _Position(GomokuAI(1, n, k), cells[:])
                b = SnapshotPosition(SnapshotAI(1, n, k), cells[:])
                before = state_signature(a)
                history = []
                for i in range(12):
                    cell = rng.choice(sorted(a.empty))
                    player = 1 + i % 2
                    self.assertEqual(a.change(cell, player, True), b.change(cell, player, True))
                    self.assertEqual(state_signature(a), state_signature(b), (n, k, i))
                    history.append((cell, player))
                for cell, player in reversed(history):
                    self.assertEqual(a.change(cell, player, False), b.change(cell, player, False))
                    self.assertEqual(state_signature(a), state_signature(b), (n, k, cell))
                self.assertEqual(state_signature(b), before)
                self.assertEqual(b._undo_stack, [])

    def test_all_64_pilot_roots_match_candidates_values_moves_stats_and_caches(self):
        for case in self.cases:
            for depth in (1, 2):
                self.assertEqual(search(GomokuAI, case, depth),
                                 search(SnapshotAI, case, depth), (case["id"], depth))

    def test_fresh_roots_match_at_depth_three(self):
        for case in self.fresh:
            self.assertEqual(search(GomokuAI, case, 3),
                             search(SnapshotAI, case, 3), case["id"])

    def test_feature_switches_keep_equal_tree_results(self):
        cases = [next(c for c in self.cases if c["family"] == "none" and c["N"] == n)
                 for n in (9, 15)]
        for options in ({"use_pattern_eval": False}, {"use_incremental_ordering": False},
                        {"use_line_cache": False}, {"use_threat_search": False},
                        {"use_fork_defense": False}, {"use_move_ordering": False},
                        {"use_transposition": False}):
            for case in cases:
                self.assertEqual(search(GomokuAI, case, 2, options),
                                 search(SnapshotAI, case, 2, options), options)

    def test_cancelled_search_restores_state_and_empty_undo_stack(self):
        case = next(c for c in self.cases if c["family"] == "none" and c["N"] == 15)
        ai = SnapshotAI(case["player"], case["N"], case["K"])
        _, cells, _, fallback = ai._prepare(case["board"], 30.)
        position = SnapshotPosition(ai, cells)
        before = state_signature(position)
        calls = 0

        def cancel():
            nonlocal calls
            calls += 1
            if calls == 24:
                raise _SearchTimeout()

        with patch.object(ai, "_check_time", side_effect=cancel):
            with self.assertRaises(_SearchTimeout):
                ai._search_root(position, 3, fallback)
        self.assertEqual(state_signature(position), before)
        self.assertEqual(position._undo_stack, [])

    def test_lifo_mismatch_is_rejected_without_mutation(self):
        ai = SnapshotAI(1, 7, 4)
        position = SnapshotPosition(ai, [0] * 49)
        position.change(24, 1, True)
        position.change(25, 2, True)
        before = state_signature(position)
        with self.assertRaisesRegex(ValueError, "LIFO"):
            position.change(24, 1, False)
        self.assertEqual(state_signature(position), before)
        position.change(25, 2, False)
        position.change(24, 1, False)
        self.assertEqual(position._undo_stack, [])

    def test_undo_does_not_recompute_line_scores_or_threat_updates(self):
        ai = SnapshotAI(1, 15, 7)
        position = SnapshotPosition(ai, [0] * 225)
        before = state_signature(position)
        position.change(112, 1, True)
        with patch.object(position, "_line_value", side_effect=AssertionError("recomputed")), \
             patch.object(position, "_strategic_line_value", side_effect=AssertionError("recomputed")), \
             patch.object(position, "_update_threat", side_effect=AssertionError("recomputed")):
            position.change(112, 1, False)
        self.assertEqual(state_signature(position), before)

    def test_public_interface_88_configurations_and_read_only_input(self):
        for n in range(5, 16):
            for k in range(3, n + 1):
                board = [[0] * n for _ in range(n)]
                board[n // 2][n // 2], board[0][0] = 1, 2
                before = copy.deepcopy(board)
                move = SnapshotAI(1, n, k).get_move(board, (0, 0), .02)
                self.assertIs(type(move), tuple)
                self.assertTrue(all(type(v) is int and 0 <= v < n for v in move))
                self.assertEqual(board[move[0]][move[1]], 0)
                self.assertEqual(board, before)

    def test_short_budget_uses_unchanged_legal_fallback(self):
        board = [[0] * 9 for _ in range(9)]
        board[4][4], board[0][0] = 1, 2
        moves = [cls(1, 9, 4).get_move(board, (0, 0), .001) for cls in VARIANTS.values()]
        self.assertEqual(*moves)

    def test_public_calls_without_deadline_choose_identical_moves(self):
        for case in self.fresh:
            results = []
            for cls in VARIANTS.values():
                ai = cls(case["player"], case["N"], case["K"])
                ai.max_depth = 2
                with patch.object(ai, "_check_time", return_value=None):
                    move = ai.get_move(case["board"], case["opening"][-1], .1)
                results.append((move, {k: v for k, v in ai.stats.items() if k != "elapsed"}))
            self.assertEqual(*results)


if __name__ == "__main__":
    unittest.main()
