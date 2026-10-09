"""Generator, same-root timing and corruption rejection; fixtures stay in memory."""

import copy
import itertools
import random
import unittest
from collections import Counter
from unittest.mock import patch

from gomoku_ai import GomokuAI, _Position, _SearchTimeout
from gomoku_game import GomokuGame
from research.balanced_positions import (
    POLICY, ROLES, brute_tactics, canonical_key, make_cases, policy_move, role_of, window_tactics,
)
from research.fork_split import SplitForkAI, VARIANTS
from research.study_balanced_forks import profile_root, summarize_games, summarize_profiles
from research.study_forks import digest
from research.verify_balanced_forks import verify


class BalancedInputTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases, cls.attempts = make_cases(202609301, 1)

    def test_window_tactics_matches_independent_placed_stone_enumeration(self):
        for case in self.cases:
            self.assertEqual(window_tactics(case["board"], case["K"]),
                             brute_tactics(case["board"], case["K"]), case["id"])

    def test_independent_forks_match_ai_incremental_fork_sets(self):
        for case in self.cases:
            ai = GomokuAI(case["player"], case["N"], case["K"])
            state = _Position(ai, [v for row in case["board"] for v in row])
            for p in (1, 2):
                found = sorted(c for c, ts in ai._forcing_targets(state, p).items()
                               if ts.bit_count() >= 2)
                self.assertEqual(found, case["tactics"]["forks"][p - 1])
                self.assertFalse(state.threats[p])

    def test_quotas_and_unique_source_trajectories(self):
        counts = Counter((c["N"], c["K"], c["family"], c["player"]) for c in self.cases)
        self.assertEqual(set(counts.values()), {1})
        self.assertEqual(len(counts), 16)
        self.assertEqual(len({(c["N"], c["K"], c["trajectory"]) for c in self.cases}), 16)

    def test_presets_and_attempt_counts_reproduce_without_tested_ai_calls(self):
        with patch.object(GomokuAI, "get_move", side_effect=AssertionError("generator used AI")):
            again, attempts = make_cases(202609301, 1)
        self.assertEqual(again, self.cases)
        self.assertEqual(attempts, self.attempts)

    def test_every_opening_move_replays_fixed_source_policy(self):
        for case in self.cases:
            game = GomokuGame(case["N"], case["K"])
            rng = random.Random(case["seed"])
            for move in case["opening"]:
                self.assertEqual(policy_move(game, rng), move)
                game.play(move)
            self.assertEqual(game.board, case["board"])
            self.assertFalse(game.finished)

    def test_rotations_and_reflections_share_key_but_colors_do_not(self):
        board = self.cases[0]["board"]
        n, k = self.cases[0]["N"], self.cases[0]["K"]
        key = canonical_key(n, k, board)
        self.assertEqual(canonical_key(n, k, [list(row) for row in zip(*board[::-1])]), key)
        self.assertEqual(canonical_key(n, k, [row[::-1] for row in board]), key)
        swapped = [[3 - v if v else 0 for v in row] for row in board]
        self.assertNotEqual(canonical_key(n, k, swapped), key)

    def test_excluding_inputs_changes_only_acceptance_not_policy(self):
        excluded = {canonical_key(c["N"], c["K"], c["board"]) for c in self.cases}
        again, _ = make_cases(202609301, 1, excluded=excluded)
        self.assertFalse(excluded & {canonical_key(c["N"], c["K"], c["board"]) for c in again})

    def test_oracles_and_policy_leave_input_unchanged(self):
        case = self.cases[0]
        before = copy.deepcopy(case["board"])
        window_tactics(case["board"], case["K"])
        brute_tactics(case["board"], case["K"])
        self.assertEqual(case["board"], before)
        game = GomokuGame(case["N"], case["K"])
        for move in case["opening"]:
            game.play(move)
        before = copy.deepcopy(game.__dict__)
        policy_move(game, random.Random(123))
        self.assertEqual(game.__dict__, before)

    def test_roles_are_relative_to_side_to_move(self):
        for case in self.cases:
            role = role_of(case["tactics"], case["player"])
            other_role = role_of(case["tactics"], 3 - case["player"])
            self.assertEqual(other_role, {"none": "none", "both": "both",
                                         "own_only": "opponent_only",
                                         "opponent_only": "own_only"}[role])

    def test_same_root_profiles_are_legal_and_restore_state(self):
        case = next(c for c in self.cases if c["family"] == "none" and c["N"] == 15)
        for cls in VARIANTS.values():
            row = profile_root(case, cls, [.1, .3])
            self.assertTrue(row["completed"])
            self.assertTrue(row["state_restored"])
            self.assertGreaterEqual(row["first_iteration_s"], row["initial_order_s"])
            self.assertEqual({c["budget_s"] for c in row["calls"]}, {.1, .3})
            self.assertTrue(all(c["error"] is None for c in row["calls"]))

    def test_cancelled_first_iteration_has_no_partial_result(self):
        case = next(c for c in self.cases if c["family"] == "none" and c["N"] == 9)
        calls = 0

        def cancel():
            nonlocal calls
            calls += 1
            if calls >= 8:
                raise _SearchTimeout()

        with patch.object(SplitForkAI, "_check_time", side_effect=cancel):
            row = profile_root(case, SplitForkAI, [.1, .3])
        self.assertFalse(row["completed"])
        self.assertIsNone(row["score"])
        self.assertIsNone(row["move"])
        self.assertTrue(row["state_restored"])

    def test_public_profile_records_input_mutation_failure(self):
        case = self.cases[0]

        def mutate(agent, board, last, budget):
            legal = next((r, c) for r, row in enumerate(board)
                         for c, value in enumerate(row) if value == 0)
            board[legal[0]][legal[1]] = 1
            return legal, .01, None

        with patch("research.study_balanced_forks.arena.call_get_move", side_effect=mutate):
            row = profile_root(case, SplitForkAI, [.1, .3])
        self.assertEqual(row["calls"][0]["error"], "input board changed")
        self.assertEqual(len(row["calls"]), 1)


class BalancedAuditTests(unittest.TestCase):
    """Synthetic outcome fixtures test the auditor; never written as evidence."""

    @classmethod
    def setUpClass(cls):
        cases, _ = make_cases(55, 1, configs=((9, 4),))
        plan = {
            "seed": 55, "configs": [(9, 4)], "roles": ROLES, "per_color": 1,
            "policy": POLICY, "cases": cases, "times": [.1, .3], "repeats": 1,
            "root_depth": 1, "root_timeout_s": 5.,
            "variant_pairs": list(itertools.combinations(VARIANTS, 2)),
            "variants": {v: {"attack": c(1, 5, 3).use_fork_attack,
                             "prevention": c(1, 5, 3).use_fork_prevention}
                         for v, c in VARIANTS.items()},
            "expected_profiles": 32, "expected_budget_calls": 64, "expected_games": 192,
        }
        profiles = []
        games = []
        for case in cases:
            legal = next(r * case["N"] + c for r, row in enumerate(case["board"])
                         for c, value in enumerate(row) if value == 0)
            for order, variant in enumerate(VARIANTS):
                profiles.append({
                    "case": case["id"], "variant": variant, "repeat": 0, "order": order,
                    "root_candidates": 1, "initial_order_s": .001, "first_iteration_s": .01,
                    "completed": True, "score": 1, "move": legal, "nodes": 1, "q_nodes": 0,
                    "state_restored": True,
                    "calls": [{"budget_s": t, "move": divmod(legal, case["N"]),
                               "elapsed_s": .01, "error": None, "search": {"depth": 1}}
                              for t in plan["times"]],
                })
            for t in plan["times"]:
                for a, b in plan["variant_pairs"]:
                    for color in (1, 2):
                        game = GomokuGame(case["N"], case["K"])
                        for move in case["opening"]:
                            game.play(move)
                        rng = random.Random(case["seed"])
                        moves = []
                        while not game.finished:
                            player, ply = game.current_player, game.move_count + 1
                            move = policy_move(game, rng)
                            game.play(move)
                            moves.append({"player": player, "ply": ply, "move": move,
                                          "elapsed_s": .01, "error": None})
                        outcome = "draw" if game.winner == 0 else (
                            "win" if game.winner == color else "loss")
                        games.append({
                            "case": case["id"], "board": case["N"], "win": case["K"],
                            "family": case["family"], "preset_player": case["player"],
                            "seed": case["seed"], "opening": case["opening"],
                            "time_limit_s": t, "variant_a": a, "variant_b": b,
                            "a_color": color, "game": color, "winner": game.winner,
                            "outcome_a": outcome,
                            "reason": "board full" if game.winner == 0 else f"{case['K']}-in-a-row",
                            "agent_a": f"{VARIANTS[a].__module__}.{VARIANTS[a].__name__}",
                            "agent_b": f"{VARIANTS[b].__module__}.{VARIANTS[b].__name__}",
                            "moves": moves,
                        })
        cls.plan = plan
        cls.profiles = {"plan_sha256": digest(plan), "complete": True, "records": profiles,
                        "summary": summarize_profiles(plan, profiles)}
        cls.matches = {"plan_sha256": digest(plan), "complete": True, "games": games,
                       "summary": summarize_games(plan, games)}

    def audit(self, plan=None, profiles=None, matches=None):
        return verify(plan or self.plan, profiles or self.profiles, matches or self.matches,
                      check_sources=False, enumerate_rules=False)

    def test_valid_fixture_is_fully_replayed(self):
        result = self.audit()
        self.assertEqual(result["replayed_games"], 192)
        self.assertEqual(result["profile_budget_calls"], 64)

    def test_role_color_stratified_bootstrap_keeps_weights_and_budgets(self):
        games = copy.deepcopy(self.matches["games"])
        for g in games:
            c = next(c for c in self.plan["cases"] if c["id"] == g["case"])
            g["outcome_a"] = "win" if c["player"] == 1 else "loss"
            if g["time_limit_s"] == .3:
                g["outcome_a"] = "win"
        rows = summarize_games(self.plan, games)
        for r in rows:
            if r["family"] == "all_roles":
                expected = .5 if r["budget_s"] == .1 else 1.
                self.assertEqual(r["score_rate"], expected)
                self.assertEqual(r["stratified_paired_bootstrap_95"], [expected, expected])

    def test_changed_outcome_with_synchronized_summary_fails_replay(self):
        matches = copy.deepcopy(self.matches)
        g = matches["games"][0]
        g["outcome_a"] = "loss" if g["outcome_a"] == "win" else "win"
        matches["summary"] = summarize_games(self.plan, matches["games"])
        with self.assertRaisesRegex(ValueError, "replay"):
            self.audit(matches=matches)

    def test_missing_color_leg_rejected(self):
        matches = copy.deepcopy(self.matches)
        matches["games"].pop()
        with self.assertRaisesRegex(ValueError, "game grid"):
            self.audit(matches=matches)

    def test_duplicate_profile_rejected(self):
        profiles = copy.deepcopy(self.profiles)
        profiles["records"][-1] = profiles["records"][0]
        with self.assertRaisesRegex(ValueError, "duplicate root"):
            self.audit(profiles=profiles)

    def test_changed_root_order_timing_rejected(self):
        profiles = copy.deepcopy(self.profiles)
        profiles["records"][0]["initial_order_s"] = 1.
        with self.assertRaisesRegex(ValueError, "ordering timing"):
            self.audit(profiles=profiles)

    def test_missing_public_budget_rejected(self):
        profiles = copy.deepcopy(self.profiles)
        profiles["records"][0]["calls"].pop()
        with self.assertRaisesRegex(ValueError, "budget call"):
            self.audit(profiles=profiles)

    def test_forged_interval_rejected(self):
        matches = copy.deepcopy(self.matches)
        matches["summary"][0]["stratified_paired_bootstrap_95"][0] = -.1
        with self.assertRaisesRegex(ValueError, "interval mismatch"):
            self.audit(matches=matches)


if __name__ == "__main__":
    unittest.main()
