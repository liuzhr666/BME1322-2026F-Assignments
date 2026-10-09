"""Extremes match the submission; intermediate flags isolate two mechanisms."""

import copy
import json
import unittest
from unittest.mock import patch

from benchmark_pvs import state_signature
from gomoku_ai import GomokuAI as SubmittedAI, _Position, _SearchTimeout
from gomoku_game import GomokuGame
from research.fork_split import (
    SplitForkAI, AttackOnlyAI, PreventionOnlyAI, NeitherAI, VARIANTS,
)
from research.study_forks import (
    board_key, classify, digest, fixed_depth, make_cases, summarize_fixed, summarize_games,
)
from research.verify_forks import verify
from test_search_quality import winning_squares


class SplitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = make_cases(20260930, 2)

    def compare_extreme(self, research, enabled):
        for case in self.cases:
            results = []
            for cls in (SubmittedAI, research):
                ai = cls(case["player"], case["N"], case["K"])
                ai.use_fork_defense = enabled if cls is SubmittedAI else True
                _, cells, _, fallback = ai._prepare(case["board"], 5)
                state = _Position(ai, cells)
                before = state_signature(state)
                candidates = ai._ordered_moves(state, ai.player_id, 0)
                result = ai._search_root(state, 2, fallback)
                results.append((candidates, result, ai.stats))
                self.assertEqual(state_signature(state), before)
            self.assertEqual(results[0], results[1], case["id"])

    def test_both_enabled_matches_submitted_tree_value_move_and_statistics(self):
        self.compare_extreme(SplitForkAI, True)

    def test_both_disabled_matches_original_combined_switch(self):
        self.compare_extreme(NeitherAI, False)

    def test_constructor_variants_change_only_two_declared_flags(self):
        reference = SplitForkAI(1, 9, 4).__dict__.copy()
        reference.pop("use_fork_attack")
        reference.pop("use_fork_prevention")
        for name, cls in VARIANTS.items():
            data = cls(1, 9, 4).__dict__.copy()
            flags = data.pop("use_fork_attack"), data.pop("use_fork_prevention")
            self.assertEqual(data, reference)
            self.assertEqual(flags, {"both": (True, True), "attack_only": (True, False),
                                     "prevention_only": (False, True), "neither": (False, False)}[name])

    def test_attack_flag_changes_own_fork_without_opponent_fork(self):
        board = [[0] * 7 for _ in range(7)]
        board[3][2:4] = [1, 1]
        board[0][0] = board[6][6] = 2
        for name, cls in VARIANTS.items():
            ai = cls(1, 7, 4)
            _, cells, _, _ = ai._prepare(board, 5)
            state = _Position(ai, cells)
            candidates = ai._ordered_moves(state, 1, 0)
            score = ai._quiescence(state, -ai.mate, ai.mate, 1, 0, 4)
            self.assertEqual(score, ai.mate - 3)
            expected = (2, 1) if ai.use_fork_attack else (31, 15)
            self.assertEqual((len(candidates), ai.stats["q_nodes"]), expected, name)

    def test_prevention_flag_matches_independent_defense_enumeration(self):
        board = [[0] * 7 for _ in range(7)]
        board[3][2:4] = [1, 1]
        board[0][0] = board[6][6] = 2
        safe = set()
        empty = [(r, c) for r in range(7) for c in range(7) if not board[r][c]]
        for r, c in empty:
            board[r][c] = 2
            unsafe = False
            for rr, cc in empty:
                if board[rr][cc]:
                    continue
                board[rr][cc] = 1
                unsafe |= len(winning_squares(board, 1, 4)) >= 2
                board[rr][cc] = 0
            if not unsafe or winning_squares(board, 2, 4):
                safe.add(r * 7 + c)
            board[r][c] = 0
        self.assertEqual(safe, {3 * 7 + 1, 3 * 7 + 4})
        for cls in VARIANTS.values():
            ai = cls(2, 7, 4)
            _, cells, _, _ = ai._prepare(board, 5)
            state = _Position(ai, cells)
            candidates = ai._ordered_moves(state, 2, 0)
            if ai.use_fork_prevention:
                self.assertEqual(set(candidates), safe)
            else:
                self.assertEqual(len(candidates), 31)

    def test_original_master_switch_still_disables_both_new_features(self):
        case = self.cases[-1]
        results = []
        for cls in VARIANTS.values():
            ai = cls(case["player"], case["N"], case["K"])
            ai.use_fork_defense = False
            _, cells, _, fallback = ai._prepare(case["board"], 5)
            results.append(ai._search_root(_Position(ai, cells), 2, fallback))
        self.assertTrue(all(value == results[0] for value in results))

    def test_interrupt_restores_every_incremental_field_for_all_variants(self):
        board = [[0] * 9 for _ in range(9)]
        board[4][4], board[3][4] = 1, 2
        for cls in VARIANTS.values():
            ai = cls(1, 9, 5)
            _, cells, _, fallback = ai._prepare(board, 5)
            state = _Position(ai, cells)
            before = state_signature(state)
            calls = 0

            def cancel():
                nonlocal calls
                calls += 1
                if calls == 24:
                    raise _SearchTimeout()

            with patch.object(ai, "_check_time", side_effect=cancel):
                with self.assertRaises(_SearchTimeout):
                    ai._search_root(state, 3, fallback)
            self.assertEqual(state_signature(state), before)

    def test_four_variants_cover_all_88_configurations_and_read_only_input(self):
        for n in range(5, 16):
            for k in range(3, n + 1):
                board = [[0] * n for _ in range(n)]
                board[n // 2][n // 2], board[0][0] = 1, 2
                before = copy.deepcopy(board)
                for cls in VARIANTS.values():
                    move = cls(1, n, k).get_move(board, (0, 0), 0.02)
                    self.assertIs(type(move), tuple)
                    self.assertTrue(all(type(v) is int for v in move))
                    self.assertTrue(0 <= move[0] < n and 0 <= move[1] < n)
                    self.assertEqual(board[move[0]][move[1]], 0)
                    self.assertEqual(board, before)

    def test_preset_generation_is_reproducible_distinct_and_stratified(self):
        again = make_cases(20260930, 2)
        self.assertEqual(self.cases, again)
        self.assertEqual(len({board_key(c["N"], c["K"], c["board"]) for c in again}), 12)
        for case in again:
            game = GomokuGame(case["N"], case["K"])
            for move in case["opening"]:
                game.play(tuple(move))
            self.assertFalse(game.finished)
            self.assertEqual(classify(game), case["tactics"])
            self.assertFalse(any(case["tactics"]["immediate"]))
            if case["family"] == "quiet_spread":
                self.assertFalse(any(case["tactics"]["forks"]))
            elif case["family"] == "prospective_fork":
                self.assertTrue(any(case["tactics"]["forks"]))
        excluded = {board_key(c["N"], c["K"], c["board"]) for c in again}
        new = make_cases(20260930, 2, excluded=excluded)
        self.assertFalse(excluded & {board_key(c["N"], c["K"], c["board"]) for c in new})

    def test_canonical_plan_hash_ignores_json_whitespace(self):
        value = {"b": [True, 1, "棋谱"], "a": 2}
        self.assertEqual(digest(value), digest(json.loads(json.dumps(value, indent=4))))

    def test_game_summaries_never_mix_time_budgets(self):
        games = []
        for budget, outcomes in [(0.1, ("win", "win")), (0.3, ("loss", "loss"))]:
            for color, outcome in enumerate(outcomes, 1):
                games.append({"board": 9, "win": 4, "time_limit_s": budget,
                              "variant_a": "both", "variant_b": "neither",
                              "family": "center_two", "case": "root", "a_color": color,
                              "outcome_a": outcome, "moves": [{"player": color, "elapsed_s": 0.01,
                                                             "search": {"depth": 1}, "error": None}]})
        rows = summarize_games(games, 7)
        self.assertEqual(len(rows), 4)
        self.assertEqual({row["score_rate"] for row in rows if row["budget_s"] == 0.1}, {1.0})
        self.assertEqual({row["score_rate"] for row in rows if row["budget_s"] == 0.3}, {0.0})
        games.pop()
        with self.assertRaises(ValueError):
            summarize_games(games, 7)

    def test_fixed_depth_measurement_reports_completion_and_legal_cell(self):
        result = fixed_depth(self.cases[0], SplitForkAI, 2)
        self.assertTrue(result["completed"])
        self.assertIs(type(result["score"]), int)
        self.assertIs(type(result["move"]), int)


class AuditTests(unittest.TestCase):
    """Artificial records exist only in memory, to test rejection of corruption."""

    @classmethod
    def setUpClass(cls):
        cases = make_cases(12345, 2)
        plan = {"configs": [(9, 4), (15, 5)], "cases_per_family": 2, "cases": cases,
                "depths": [1], "repeats": 1, "times": [0.1],
                "variant_pairs": [("both", "neither")], "seed": 7,
                "expected_fixed_measurements": 48, "expected_games": 24}
        rows = []
        games = []
        for case in cases:
            empty = next(r * case["N"] + c for r, row in enumerate(case["board"])
                         for c, value in enumerate(row) if value == 0)
            for order, variant in enumerate(VARIANTS):
                rows.append({"case": case["id"], "depth": 1, "repeat": 0,
                             "variant": variant, "order": order, "completed": True,
                             "score": 0, "move": empty, "elapsed_s": 0.001, "nodes": 1,
                             "q_nodes": 0, "root_candidates": 1, "tt_hits": 0})
            for color in (1, 2):
                game = GomokuGame(case["N"], case["K"])
                for move in case["opening"]:
                    game.play(tuple(move))
                moves = []
                while not game.finished:
                    move = next((r, c) for r, row in enumerate(game.board)
                                for c, value in enumerate(row) if value == 0)
                    moves.append({"ply": game.move_count + 1, "player": game.current_player,
                                  "move": move, "elapsed_s": 0.001, "error": None,
                                  "search": {"depth": 1}})
                    game.play(move)
                games.append({"case": case["id"], "board": case["N"], "win": case["K"],
                              "family": case["family"], "seed": case["seed"],
                              "opening": case["opening"], "time_limit_s": 0.1,
                              "variant_a": "both", "variant_b": "neither",
                              "a_color": color, "game": color,
                              "agent_a": "research.fork_split.SplitForkAI",
                              "agent_b": "research.fork_split.NeitherAI",
                              "winner": game.winner, "moves": moves,
                              "reason": "board full" if game.winner == 0 else f"{case['K']}-in-a-row",
                              "outcome_a": "draw" if game.winner == 0 else
                              "win" if game.winner == color else "loss"})
        cls.plan = plan
        cls.fixed = {"plan_sha256": digest(plan), "records": rows,
                     "summary": summarize_fixed(plan, rows)}
        cls.matches = {"plan_sha256": digest(plan), "complete": True, "games": games,
                       "summary": summarize_games(games, plan["seed"])}

    def test_artificial_complete_records_pass_replay(self):
        self.assertEqual(verify(self.plan, self.fixed, self.matches, False)["replayed_games"], 24)

    def test_rejects_outcome_corruption_even_with_matching_summary(self):
        corrupt = copy.deepcopy(self.matches)
        record = next(g for g in corrupt["games"] if g["outcome_a"] != "draw")
        record["outcome_a"] = "loss" if record["outcome_a"] == "win" else "win"
        corrupt["summary"] = summarize_games(corrupt["games"], self.plan["seed"])
        with self.assertRaisesRegex(ValueError, "outcome disagrees"):
            verify(self.plan, self.fixed, corrupt, False)

    def test_rejects_duplicate_measurement_and_changed_interval(self):
        fixed = copy.deepcopy(self.fixed)
        fixed["records"].append(fixed["records"][0])
        with self.assertRaisesRegex(ValueError, "duplicate fixed"):
            verify(self.plan, fixed, self.matches, False)
        corrupt = copy.deepcopy(self.matches)
        corrupt["summary"][0]["paired_bootstrap_95"][0] += 0.1
        with self.assertRaisesRegex(ValueError, "summary/interval"):
            verify(self.plan, self.fixed, corrupt, False)

    def test_rejects_missing_color_leg(self):
        corrupt = copy.deepcopy(self.matches)
        corrupt["games"].pop()
        with self.assertRaisesRegex(ValueError, "every preregistered"):
            verify(self.plan, self.fixed, corrupt, False)


if __name__ == "__main__":
    unittest.main(verbosity=2)
