"""Score properties, isolated candidate, search/state and audit counterexamples."""

import ast
import copy
import inspect
import itertools
import json
import random
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from unittest.mock import patch

import arena
import gomoku_ai_v2 as v2
import gomoku_ai_large_k as candidate
from benchmark import run_game
from research.large_k_scoring import (
    VARIANTS, NoCliffPosition, SmoothPosition, StudyAI, board_oracle,
    cliff_case, line_oracle, make_cases, reward_oracle,
)
from research.study_forks import digest
from research.study_large_k import (
    ROOT, diagnostic, fixed_search, summarize_fixed, summarize_games, summarize_public,
    tree_signature,
)
from research.study_v2 import signature
from research.verify_large_k import verify


class LargeKTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases, cls.attempts = make_cases(202609304)

    def test_module_only_adds_score_position_name_and_public_constructor(self):
        original = ast.parse(inspect.getsource(v2))
        changed = ast.parse(inspect.getsource(candidate))
        changed.body = [n for n in changed.body
                        if not isinstance(n, ast.ClassDef) or n.name != "_SmoothPosition"]
        for n in changed.body:
            if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "NAME"
                                                for t in n.targets):
                n.value = ast.Constant("WindowSearchV2")
            if isinstance(n, ast.ClassDef) and n.name == "GomokuAI":
                for method in n.body:
                    if isinstance(method, ast.FunctionDef) and method.name == "get_move":
                        for name in ast.walk(method):
                            if isinstance(name, ast.Name) and name.id == "_SmoothPosition":
                                name.id = "_SnapshotPosition"
        self.assertEqual(ast.dump(original, include_attributes=False),
                         ast.dump(changed, include_attributes=False))

    def test_study_public_schedule_only_changes_position_constructor(self):
        original = ast.parse(textwrap.dedent(inspect.getsource(v2.GomokuAI.get_move)))
        changed = ast.parse(textwrap.dedent(inspect.getsource(StudyAI.get_move)))
        original.body[0].body.pop(0)  # Public protocol docstring.

        class Normalize(ast.NodeTransformer):
            def visit_Attribute(self, node):
                if isinstance(node.value, ast.Name) and node.value.id == "self" and node.attr == "position_class":
                    return ast.Name(id="_SnapshotPosition", ctx=ast.Load())
                return self.generic_visit(node)

        self.assertEqual(ast.dump(original, include_attributes=False),
                         ast.dump(Normalize().visit(changed), include_attributes=False))

    def test_cliff_reproduced_and_both_new_scores_remove_it(self):
        rows = diagnostic()["variants"]
        self.assertEqual((rows["baseline"]["before"]["total"], rows["baseline"]["after"]["total"]),
                         (7621, 7558))
        for mode in ("no_cliff", "smooth"):
            self.assertGreater(rows[mode]["strategic_delta"], 0)
            self.assertGreater(rows[mode]["total_delta"], 0)
        self.assertEqual({(r["before"]["window"], r["before"]["pattern"],
                           r["after"]["window"], r["after"]["pattern"]) for r in rows.values()},
                         {(3500, 4121, 3510, 4128)})

    def test_reward_monotonic_normalized_and_superadditive_all_large_k(self):
        for n in range(6, 16):
            for k in range(6, n + 1):
                for mode, cls in (("smooth", SmoothPosition), ("no_cliff", NoCliffPosition)):
                    p = cls(VARIANTS[mode](1, n, k), [0] * (n * n))
                    values = [p._corridor_reward(c) for c in range(n + 1)]
                    self.assertEqual(values, [reward_oracle(c, k, mode) for c in range(n + 1)])
                    self.assertEqual(values[0], 0)
                    self.assertEqual(values[k - 2], 80)
                    self.assertEqual(values, sorted(values))
                    for a in range(n + 1):
                        for b in range(n - a + 1):
                            self.assertGreaterEqual(values[a + b], values[a] + values[b])

    def test_small_counts_have_positive_smooth_signal_and_no_terminal_reset(self):
        p = SmoothPosition(VARIANTS["smooth"](1, 15, 7), [0] * 225)
        self.assertEqual([p._corridor_reward(c) for c in range(8)],
                         [0, 9, 22, 38, 57, 80, 105, 134])

    def test_exhaustive_short_line_color_symmetry_and_monotone_own_additions(self):
        for values in itertools.product((0, 1, 2), repeat=6):
            for mode in ("no_cliff", "smooth"):
                before = line_oracle(values, 6, mode)
                swapped = [3 - v if v else 0 for v in values]
                self.assertEqual(before, -line_oracle(swapped, 6, mode))
                for i, v in enumerate(values):
                    if v:
                        continue
                    for player in (1, 2):
                        after = list(values)
                        after[i] = player
                        delta = line_oracle(after, 6, mode) - before
                        self.assertGreaterEqual(delta if player == 1 else -delta, 0)

    def test_long_corridor_blocking_does_not_reward_opponent_split(self):
        values = [2] * 5 + [0] * 5 + [2] * 5
        for mode in ("no_cliff", "smooth"):
            before = line_oracle(values, 6, mode)
            values[7] = 1
            self.assertGreaterEqual(line_oracle(values, 6, mode), before)
            values[7] = 0
        self.assertEqual(line_oracle(values, 6, "smooth"), -350)
        values[7] = 1
        self.assertEqual(line_oracle(values, 6, "smooth"), -224)

    def test_complete_score_matches_independent_board_enumerator_all_88_configs(self):
        rng = random.Random(707)
        for n in range(5, 16):
            for k in range(3, n + 1):
                board = [[rng.choice((0, 0, 1, 2)) for _ in range(n)] for _ in range(n)]
                swapped = [[3 - v if v else 0 for v in row] for row in board]
                for mode, cls in VARIANTS.items():
                    ai = cls(1, n, k)
                    p = ai.position_class(ai, [v for row in board for v in row])
                    q = ai.position_class(ai, [v for row in swapped for v in row])
                    self.assertEqual(p.strategic_score, board_oracle(board, k, mode), (n, k, mode))
                    self.assertEqual(p.strategic_score, -q.strategic_score)
                    self.assertEqual(p.evaluate(1), -p.evaluate(2))

    def test_incremental_rebuild_and_snapshot_undo_all_88_configs(self):
        rng = random.Random(708)
        for n in range(5, 16):
            for k in range(3, n + 1):
                for mode, cls in VARIANTS.items():
                    ai = cls(1, n, k)
                    p = ai.position_class(ai, [0] * (n * n))
                    before = signature(p)
                    history = [(c, 1 + i % 2) for i, c in enumerate(rng.sample(range(n * n), 10))]
                    for cell, player in history:
                        p.change(cell, player, True)
                        rebuilt = ai.position_class(ai, p.cells[:])
                        self.assertEqual(signature(p), signature(rebuilt), (n, k, mode))
                    for cell, player in reversed(history):
                        p.change(cell, player, False)
                    self.assertEqual(signature(p), before)
                    self.assertFalse(p._undo_stack)

    def test_all_88_public_configs_read_only_legal_and_immediate_attack_block(self):
        for n in range(5, 16):
            for k in range(3, n + 1):
                board = [[0] * n for _ in range(n)]
                board[n // 2][n // 2], board[0][0] = 1, 2
                before = copy.deepcopy(board)
                move = candidate.GomokuAI(1, n, k).get_move(board, (0, 0), .02)
                self.assertIs(type(move), tuple)
                self.assertTrue(all(type(v) is int for v in move))
                self.assertIsNone(arena.validate_move(move, board))
                self.assertEqual(board, before)
                for owner in (1, 2):
                    tactical = [[0] * n for _ in range(n)]
                    tactical[n // 2][:k - 1] = [owner] * (k - 1)
                    self.assertEqual(candidate.GomokuAI(1, n, k).get_move(tactical, None, .2),
                                     (n // 2, k - 1))

    def test_cancelled_score_search_restores_full_state(self):
        c = next(c for c in self.cases if c["N"] == 15 and c["K"] == 7)
        for cls in VARIANTS.values():
            ai = cls(c["player"], c["N"], c["K"])
            _, cells, _, fallback = ai._prepare(c["board"], 30.)
            p = ai.position_class(ai, cells)
            before = signature(p)
            calls = 0

            def cancel():
                nonlocal calls
                calls += 1
                if calls == 12:
                    raise v2._SearchTimeout()

            with patch.object(ai, "_check_time", side_effect=cancel), self.assertRaises(v2._SearchTimeout):
                ai._search_root(p, 3, fallback)
            self.assertEqual(signature(p), before)
            self.assertFalse(p._undo_stack)

    def test_small_k_search_is_unchanged(self):
        for n, k in ((5, 3), (9, 4), (15, 5)):
            board = [[0] * n for _ in range(n)]
            board[n // 2][n // 2], board[0][0] = 1, 2
            c = {"N": n, "K": k, "player": 1, "board": board}
            rows = [tree_signature(fixed_search(c, mode, 2)) for mode in VARIANTS]
            self.assertEqual(rows[0], rows[1])
            self.assertEqual(rows[0], rows[2])

    def test_standalone_candidate_matches_smooth_public_wrapper(self):
        for c in self.cases[::4]:
            rows = []
            for cls in (candidate.GomokuAI, VARIANTS["smooth"]):
                ai = cls(c["player"], c["N"], c["K"])
                ai.max_depth = 2
                with patch.object(ai, "_check_time", return_value=None):
                    move = ai.get_move(c["board"], tuple(c["opening"][-1]), 1.)
                rows.append((move, {k: v for k, v in ai.stats.items() if k != "elapsed"},
                             ai._table, ai._line_cache))
            self.assertEqual(*rows)

    def test_mate_bound_remains_above_new_scores(self):
        for n in range(6, 16):
            for k in range(6, n + 1):
                for cls in VARIANTS.values():
                    ai = cls(1, n, k)
                    for player in (1, 2):
                        p = ai.position_class(ai, [player] * (n * n))
                        self.assertLess(abs(p.evaluate(1)), ai.mate - n * n - ai.threat_depth)

    def test_new_roots_are_distinct_balanced_and_reproducible(self):
        self.assertEqual((self.cases, self.attempts), make_cases(202609304))
        self.assertEqual(len(self.cases), 32)
        self.assertEqual(len({c["seed"] for c in self.cases}), 32)

    def test_candidate_loads_and_moves_with_only_one_file_in_isolated_process(self):
        with tempfile.TemporaryDirectory(prefix="large-k-alone-") as directory:
            path = Path(directory) / "candidate.py"
            path.write_bytes((ROOT / "gomoku_ai_large_k.py").read_bytes())
            code = (
                "import importlib.util,sys,json;"
                "s=importlib.util.spec_from_file_location('candidate',sys.argv[1]);"
                "m=importlib.util.module_from_spec(s);s.loader.exec_module(m);"
                "b=[[0]*15 for _ in range(15)];b[7][7]=1;b[0][0]=2;"
                "v=m.GomokuAI(1,15,7).get_move(b,(0,0),.05);"
                "assert type(v) is tuple and all(type(x) is int for x in v);"
                "assert 0<=v[0]<15 and 0<=v[1]<15 and not b[v[0]][v[1]];"
                "print(json.dumps({'name':m.NAME,'move':v}))"
            )
            run = subprocess.run([sys.executable, "-I", "-B", "-S", "-c", code, str(path)],
                                 cwd=directory, capture_output=True, text=True, timeout=20)
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertEqual(json.loads(run.stdout)["name"], "WindowSearchLargeK")


class LargeKAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cases, _ = make_cases(202609305)
        cases = [c for c in cases if c["N"] == 9 and c["family"] == "uniform_mid"]
        match_case = next(c for c in cases if c["cohort"] == "validation" and c["player"] == 1)
        cls.plan = {
            "cases": cases, "configs": [[9, 6]], "families": ["uniform_mid"],
            "depths": [2], "fixed_repeats": 1, "times": [.05],
            "match_cases": [match_case["id"]], "variant_pairs": [["baseline", "no_cliff"]],
            "expected_fixed_records": 12, "expected_public_records": 12, "expected_games": 2,
        }
        records, calls = [], []
        for c in cases:
            empty = next((r, cc) for r in range(9) for cc in range(9) if not c["board"][r][cc])
            for index, mode in enumerate(VARIANTS):
                records.append({"case": c["id"], "depth": 2, "repeat": 0,
                                "variant": mode, "order": index, **fixed_search(c, mode, 2)})
                calls.append({"case": c["id"], "budget_s": .05, "variant": mode, "order": index,
                              "move": empty, "elapsed_s": .001, "error": None, "search": {"depth": 1}})
        games = []
        for leg in (0, 1):
            g = run_game(9, 6, .05, "baseline_vs_no_cliff", 6, leg, match_case["seed"],
                         ai_class=VARIANTS["baseline"], opponent_class=VARIANTS["no_cliff"],
                         opening=match_case["opening"])
            g.update(case=match_case["id"], family=match_case["family"],
                     variant_a="baseline", variant_b="no_cliff")
            games.append(g)
        cls.fixed = {"plan_sha256": digest(cls.plan), "complete": True, "records": records,
                     "summary": summarize_fixed(cls.plan, records)}
        cls.public = {"plan_sha256": digest(cls.plan), "complete": True, "records": calls,
                      "summary": summarize_public(cls.plan, calls)}
        cls.matches = {"plan_sha256": digest(cls.plan), "complete": True, "games": games,
                       "summary": summarize_games(games)}

    def audit(self, fixed=None, public=None, matches=None, recheck=False):
        return verify(self.plan, fixed or self.fixed, public or self.public, matches or self.matches,
                      check_sources=False, recheck_trees=recheck)

    def test_valid_fixture(self):
        result = self.audit()
        self.assertEqual(result["replayed_games"], 2)

    def test_duplicate_fixed_and_undo_failure_rejected(self):
        for duplicate in (True, False):
            fixed = copy.deepcopy(self.fixed)
            if duplicate:
                fixed["records"].append(fixed["records"][0])
            else:
                fixed["records"][0]["undo_stack_empty"] = False
            with self.assertRaises(ValueError):
                self.audit(fixed=fixed)

    def test_changed_score_cannot_be_laundered_by_updating_summary(self):
        fixed = copy.deepcopy(self.fixed)
        fixed["records"][0]["score"] += 1
        fixed["summary"] = summarize_fixed(self.plan, fixed["records"])
        with self.assertRaisesRegex(ValueError, "independent tree"):
            self.audit(fixed=fixed, recheck=True)

    def test_false_outcome_even_with_synchronized_summary_rejected(self):
        games = copy.deepcopy(self.matches)
        first = games["games"][0]
        first["outcome_a"] = "win" if first["outcome_a"] != "win" else "loss"
        games["summary"] = summarize_games(games["games"])
        with self.assertRaisesRegex(ValueError, "outcome"):
            self.audit(matches=games)

    def test_timeout_and_missing_color_leg_rejected(self):
        public = copy.deepcopy(self.public)
        public["records"][0]["elapsed_s"] = .06
        with self.assertRaisesRegex(ValueError, "public protocol"):
            self.audit(public=public)
        matches = copy.deepcopy(self.matches)
        matches["games"].pop()
        with self.assertRaisesRegex(ValueError, "incomplete match"):
            self.audit(matches=matches)


if __name__ == "__main__":
    unittest.main()
