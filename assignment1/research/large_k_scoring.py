"""Three score-only variants, plus an independent full-board score oracle."""

import random
import time
from itertools import groupby

from gomoku_ai_v2 import GomokuAI as V2AI, _SnapshotPosition as BaselinePosition, _SearchTimeout
from gomoku_ai_large_k import _SmoothPosition as SmoothPosition
from gomoku_game import GomokuGame
from research.balanced_positions import canonical_key, policy_move, window_tactics

CONFIGS = ((9, 6), (15, 7), (15, 10), (15, 15))
FAMILIES = ("uniform_mid", "policy_mid")


class NoCliffPosition(SmoothPosition):
    def _corridor_reward(self, count):
        return 40 * max(0, count - self.ai.win_length + 4)


class StudyAI(V2AI):
    """All study variants keep the same public schedule and snapshot backend."""

    position_class = BaselinePosition

    def get_move(self, board, last_opponent_move, time_limit):
        started, cells, empty, best_move = self._prepare(board, time_limit)
        n = self.board_size
        try:
            if len(empty) == n * n:
                self.stats["reason"] = "opening"
            elif len(empty) == 1:
                self.stats["reason"] = "only move"
            elif time_limit <= 0.003:
                self.stats["reason"] = "short budget"
            else:
                self._check_time()
                position = self.position_class(self, cells)
                winning = position.threats[self.player_id]
                blocks = position.threats[3 - self.player_id]
                if winning:
                    best_move = min(winning)
                    self.stats["reason"] = "immediate win"
                elif len(blocks) == 1:
                    best_move = next(iter(blocks))
                    self.stats["reason"] = "forced block"
                else:
                    best_move = self._ordered_moves(position, self.player_id, 0)[0]
                    depths = range(1, self.max_depth + 1) if self.iterative_deepening else (self.max_depth,)
                    for depth in depths:
                        value, move = self._search_root(position, depth, best_move)
                        best_move = move
                        self.stats.update(depth=depth, reason="search")
                        if abs(value) >= self.mate - n * n - self.threat_depth:
                            break
        except _SearchTimeout:
            pass
        self.stats["tt_entries"] = len(self._table)
        self.stats["elapsed"] = time.perf_counter() - started
        return divmod(best_move, n)


class NoCliffAI(StudyAI):
    position_class = NoCliffPosition


class SmoothAI(StudyAI):
    position_class = SmoothPosition


VARIANTS = {"baseline": StudyAI, "no_cliff": NoCliffAI, "smooth": SmoothAI}


def reward_oracle(count, k, mode):
    if mode == "baseline":
        return 40 * (count - k + 4) if k - 3 <= count <= k - 2 else 0
    if mode == "no_cliff":
        return max(0, 40 * (count - (k - 4)))
    if mode == "smooth":
        # Independent algebraic form; all arithmetic is exact integer arithmetic.
        return (40 * count * count + 40 * count * (k - 2)) // ((k - 2) ** 2)
    raise ValueError("unknown score mode")


def line_oracle(values, k, mode):
    total = 0
    for owner in (1, 2):
        for blocked, cells in groupby(values, key=lambda v: v == 3 - owner):
            segment = list(cells)
            if not blocked and len(segment) >= k:
                reward = reward_oracle(segment.count(owner), k, mode)
                total += reward if owner == 1 else -reward
    return total


def board_oracle(board, k, mode):
    if k < 6:
        return 0
    n, total = len(board), 0
    for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
        for r in range(n):
            for c in range(n):
                if 0 <= r - dr < n and 0 <= c - dc < n:
                    continue
                values, rr, cc = [], r, c
                while 0 <= rr < n and 0 <= cc < n:
                    values.append(board[rr][cc])
                    rr, cc = rr + dr, cc + dc
                total += line_oracle(values, k, mode)
    return total


def cliff_case():
    board = [[0] * 15 for _ in range(15)]
    board[7][:5] = [1] * 5
    for c in (0, 2, 4, 6, 8):
        board[14][c] = 2
    return {"N": 15, "K": 7, "player": 1, "board": board, "move": [7, 14]}


def make_cases(seed, *, excluded=()):
    """One root per independent trajectory; never ask a measured AI to choose it."""
    seen = set(excluded)
    cases, attempts = [], {}
    for n, k in CONFIGS:
        for family_index, family in enumerate(FAMILIES):
            for player in (1, 2):
                for repeat in range(2):
                    # Two disjoint trajectory-seed cohorts; validation is not tuned.
                    cohort = "development" if repeat == 0 else "validation"
                    target = (14 if n == 9 else 24) if family == "uniform_mid" else (
                        24 if n == 9 else 48)
                    target += player == 2
                    for attempt in range(1000):
                        source_seed = (seed + n * 10000000 + k * 100000 +
                                       family_index * 10000 + player * 2000 +
                                       repeat * 1000 + attempt)
                        rng = random.Random(source_seed)
                        game = GomokuGame(n, k)
                        opening = []
                        for _ in range(target):
                            if family == "policy_mid":
                                move = policy_move(game, rng)
                            else:
                                empty = [(r, c) for r in range(n) for c in range(n)
                                         if game.board[r][c] == 0]
                                move = rng.choice(empty)
                            opening.append(list(move))
                            game.play(move)
                            if game.finished:
                                break
                        if game.finished:
                            continue
                        tactics = window_tactics(game.board, k)
                        key = canonical_key(n, k, game.board)
                        if any(tactics["immediate"]) or key in seen:
                            continue
                        if game.current_player != player:
                            raise AssertionError("sampling parity mismatch")
                        case_id = f"{cohort}/{n}_{k}_{family}_p{player}"
                        cases.append({
                            "id": case_id, "N": n, "K": k, "family": family,
                            "player": player, "cohort": cohort, "seed": source_seed,
                            "attempt": attempt, "opening": opening,
                            "board": [row[:] for row in game.board], "tactics": tactics,
                        })
                        seen.add(key)
                        attempts[case_id] = attempt + 1
                        break
                    else:
                        raise RuntimeError(f"could not fill {n},{k},{family},{player},{repeat}")
    return cases, attempts
