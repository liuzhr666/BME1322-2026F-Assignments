"""Generalized Gomoku: iterative-deepening negamax with alpha-beta pruning.

This file is self-contained and uses only the Python standard library.
"""

import math
import random
import time

NAME = "WindowSearchLargeK"
DIRECTIONS = ((0, 1), (1, 0), (1, 1), (1, -1))


class _SearchTimeout(Exception):
    pass


class _Position:
    """Private board with incremental K-window scores and winning squares."""

    def __init__(self, ai, cells):
        self.ai = ai
        self.cells = cells
        self.empty = {i for i, value in enumerate(cells) if value == 0}
        self.counts = [[0] * len(ai.windows) for _ in range(3)]
        self.masks = []
        self.threats = [{}, {}, {}]
        self.forcing_windows = [set(), set(), set()]
        self.priorities = [0] * len(cells)
        self.near = [0] * len(cells)
        self.bitboards = [0, 0, 0]
        self.score = 0  # Always from Black's perspective.
        for index, window in enumerate(ai.windows):
            mask = 0
            for cell in window:
                player = cells[cell]
                if player:
                    self.counts[player][index] += 1
                else:
                    mask |= 1 << cell
            self.masks.append(mask)
            self.score += self._value(index)
            self._update_threat(index, 1)
            if ai.use_incremental_ordering:
                value = self._priority_value(index)
                for cell in window:
                    self.priorities[cell] += value
        for cell, player in enumerate(cells):
            if player:
                self.bitboards[player] |= 1 << cell
                for neighbor in ai.neighbors[cell]:
                    self.near[neighbor] += 1
        self.line_scores = [self._line_value(line) for line in ai.lines] if ai.use_pattern_eval else []
        self.pattern_score = sum(self.line_scores)
        if ai.win_length >= 6:
            self.strategic_line_scores = [
                self._strategic_line_value(line) for line in ai.lines
            ]
            self.strategic_score = sum(self.strategic_line_scores)
        else:
            self.strategic_line_scores = []
            self.strategic_score = 0

    def _line_value(self, line):
        """Reward extendible runs: two open ends weigh four, one end weighs one."""
        values = tuple(self.cells[cell] for cell in line)
        cache = self.ai._line_cache
        if self.ai.use_line_cache and values in cache:
            return cache[values]
        total = 0
        for player in (1, 2):
            start = 0
            while start < len(values):
                if values[start] == 3 - player:
                    start += 1
                    continue
                end = start
                while end < len(values) and values[end] != 3 - player:
                    end += 1
                if end - start >= self.ai.win_length:
                    index = start
                    while index < end:
                        if values[index] == 0:
                            index += 1
                            continue
                        stop = index + 1
                        while stop < end and values[stop] == player:
                            stop += 1
                        open_ends = int(index > start) + int(stop < end)
                        multiplier = (0, 1, 4)[open_ends]
                        count = min(stop - index, self.ai.win_length)
                        value = multiplier * self.ai.weights[count]
                        total += value if player == 1 else -value
                        index = stop
                start = end + 1
        if self.ai.use_line_cache and len(cache) < 32768:
            cache[values] = total
        return total

    def _priority_value(self, index):
        black, white = self.counts[1][index], self.counts[2][index]
        if black and white:
            return 0
        if black == white == 0:
            return 2
        return self.ai.weight_deltas[black or white]

    def _value(self, index):
        black, white = self.counts[1][index], self.counts[2][index]
        if black and white:
            return 0
        return self.ai.weights[black] - self.ai.weights[white]

    def _update_threat(self, index, delta):
        black, white = self.counts[1][index], self.counts[2][index]
        target = self.ai.win_length - 1
        player = 1 if black == target and white == 0 else 0
        if white == target and black == 0:
            player = 2
        if player:
            cell = self.masks[index].bit_length() - 1
            counts = self.threats[player]
            count = counts.get(cell, 0) + delta
            if count:
                counts[cell] = count
            else:
                del counts[cell]
        target -= 1
        player = 1 if black == target and white == 0 else 0
        if white == target and black == 0:
            player = 2
        if player:
            if delta > 0:
                self.forcing_windows[player].add(index)
            else:
                self.forcing_windows[player].remove(index)

    def change(self, cell, player, placing):
        """Apply or undo one move; return whether it completes a K-window."""
        delta = 1 if placing else -1
        self.cells[cell] = player if placing else 0
        self.bitboards[player] ^= 1 << cell
        if placing:
            self.empty.remove(cell)
        else:
            self.empty.add(cell)
        won = False
        for index in self.ai.memberships[cell]:
            old_priority = self._priority_value(index) if self.ai.use_incremental_ordering else 0
            self._update_threat(index, -1)
            self.score -= self._value(index)
            self.counts[player][index] += delta
            self.masks[index] ^= 1 << cell
            self.score += self._value(index)
            self._update_threat(index, 1)
            if self.ai.use_incremental_ordering:
                difference = self._priority_value(index) - old_priority
                if difference:
                    for square in self.ai.windows[index]:
                        self.priorities[square] += difference
            won |= self.counts[player][index] >= self.ai.win_length
        for neighbor in self.ai.neighbors[cell]:
            self.near[neighbor] += delta
        if self.ai.use_pattern_eval:
            for index in self.ai.line_memberships[cell]:
                value = self._line_value(self.ai.lines[index])
                self.pattern_score += value - self.line_scores[index]
                self.line_scores[index] = value
        if self.ai.win_length >= 6:
            for index in self.ai.line_memberships[cell]:
                value = self._strategic_line_value(self.ai.lines[index])
                self.strategic_score += value - self.strategic_line_scores[index]
                self.strategic_line_scores[index] = value
        return won

    def evaluate(self, player):
        value = self.score + self.pattern_score + self.strategic_score
        return value if player == 1 else -value

    def _strategic_value(self, player):
        """Evaluate long-term strategic potential for large K.

        Rewards extendable sequences with K-3 to K-2 pieces, encouraging
        space control and multiple threats rather than single-line focus.
        The stored score is always from Black's perspective.
        """
        value = self.strategic_score
        return value if player == 1 else -value

    def _strategic_line_value(self, line):
        """Return one line's large-K strategic score from Black's view.

        For each color, a corridor is a maximal part of the line that is not
        blocked by the opponent. Empty cells remain available space, so a
        corridor can contain several same-color stones separated by gaps.
        Both colors use the same rule; White's contribution is subtracted.
        """
        k = self.ai.win_length
        total = 0
        for owner in (1, 2):
            opponent = 3 - owner
            start = 0
            for end in range(len(line) + 1):
                if end < len(line) and self.cells[line[end]] != opponent:
                    continue
                count = sum(self.cells[line[index]] == owner for index in range(start, end))
                segment_len = end - start
                if count and segment_len >= k and k - 3 <= count <= k - 2:
                    reward = 40 * (count - k + 4)
                    total += reward if owner == 1 else -reward
                start = end + 1
        return total


class _SnapshotPosition(_Position):
    """Placing uses the submitted update; undo restores an exact shallow snapshot.

    Search always undoes in LIFO order. Extra storage is proportional to search
    depth times the window/board arrays. No global evaluation cache is reverted.
    """

    def __init__(self, ai, cells):
        super().__init__(ai, cells)
        self._undo_stack = []
        self.peak_undo_depth = 0

    def change(self, cell, player, placing):
        if placing:
            snapshot = (
                self.counts[player][:], self.masks[:],
                self.threats[1].copy(), self.threats[2].copy(),
                self.forcing_windows[1].copy(), self.forcing_windows[2].copy(),
                self.priorities[:], self.near[:], self.bitboards[:],
                self.line_scores[:], self.strategic_line_scores[:],
                self.score, self.pattern_score, self.strategic_score,
            )
            self._undo_stack.append((cell, player, snapshot))
            self.peak_undo_depth = max(self.peak_undo_depth, len(self._undo_stack))
            return super().change(cell, player, True)
        if not self._undo_stack or self._undo_stack[-1][:2] != (cell, player):
            raise ValueError("snapshot undo requires matching LIFO placement")
        _, _, snapshot = self._undo_stack.pop()
        (counts, masks, black_threats, white_threats, black_forcing, white_forcing,
         priorities, near, bitboards, lines, strategic_lines,
         score, pattern_score, strategic_score) = snapshot
        self.cells[cell] = 0
        self.empty.add(cell)
        self.counts[player][:] = counts
        self.masks[:] = masks
        for p, threats, forcing in ((1, black_threats, black_forcing),
                                   (2, white_threats, white_forcing)):
            self.threats[p].clear()
            self.threats[p].update(threats)
            self.forcing_windows[p].clear()
            self.forcing_windows[p].update(forcing)
        self.priorities[:] = priorities
        self.near[:] = near
        self.bitboards[:] = bitboards
        self.line_scores[:] = lines
        self.strategic_line_scores[:] = strategic_lines
        self.score, self.pattern_score, self.strategic_score = score, pattern_score, strategic_score
        return any(self.counts[player][i] >= self.ai.win_length for i in self.ai.memberships[cell])


class _SmoothPosition(_SnapshotPosition):
    """Large-K corridor reward without the old upper-threshold score drop."""

    def _corridor_reward(self, count):
        target = self.ai.win_length - 2
        # Matches the old 80 points at count == K-2. Do not cap the count:
        # the linear/quadratic reward is superadditive, so blocking an enemy
        # corridor cannot increase its reward merely by splitting it in two.
        return 40 * count * (count + target) // (target * target)

    def _strategic_line_value(self, line):
        k = self.ai.win_length
        total = 0
        for owner in (1, 2):
            opponent = 3 - owner
            start = 0
            for end in range(len(line) + 1):
                if end < len(line) and self.cells[line[end]] != opponent:
                    continue
                count = sum(self.cells[line[index]] == owner for index in range(start, end))
                if count and end - start >= k:
                    reward = self._corridor_reward(count)
                    total += reward if owner == 1 else -reward
                start = end + 1
        return total


class GomokuAI:
    """Gomoku AI Protocol v1. No local modules or third-party packages needed."""

    def __init__(self, player_id: int, board_size: int, win_length: int):
        if type(player_id) is not int or player_id not in (1, 2):
            raise ValueError("player_id must be 1 or 2")
        if type(board_size) is not int or type(win_length) is not int:
            raise ValueError("board_size and win_length must be integers")
        if not 3 <= win_length <= board_size:
            raise ValueError("require 3 <= win_length <= board_size")
        self.player_id = player_id
        self.board_size = board_size
        self.win_length = win_length
        # The benchmark changes max_depth for the depth ablation only.
        self.max_depth = 6
        # These switches exist for controlled optimization experiments.
        self.use_transposition = True
        self.use_threat_search = True
        self.use_pattern_eval = True
        self.use_move_ordering = True
        self.iterative_deepening = True
        self.use_incremental_ordering = True
        self.use_line_cache = True
        self.use_fork_defense = True
        self.threat_depth = 4
        self._table = {}
        self._line_cache = {}
        self.stats = {}
        self.windows = []
        self.memberships = [[] for _ in range(board_size * board_size)]
        self.neighbors = []
        self.centrality = []
        self.lines = []
        self.line_memberships = [[] for _ in range(board_size * board_size)]
        n, k = board_size, win_length
        for row in range(n):
            for col in range(n):
                cell = row * n + col
                self.centrality.append(-abs(2 * row - n + 1) - abs(2 * col - n + 1))
                self.neighbors.append(tuple(
                    r * n + c
                    for r in range(max(0, row - 2), min(n, row + 3))
                    for c in range(max(0, col - 2), min(n, col + 3))
                    if (r, c) != (row, col)
                ))
                for dr, dc in DIRECTIONS:
                    if not (0 <= row - dr < n and 0 <= col - dc < n):
                        line = []
                        r, c = row, col
                        while 0 <= r < n and 0 <= c < n:
                            line.append(r * n + c)
                            r, c = r + dr, c + dc
                        if len(line) >= k:
                            index = len(self.lines)
                            self.lines.append(tuple(line))
                            for square in line:
                                self.line_memberships[square].append(index)
                    if 0 <= row + (k - 1) * dr < n and 0 <= col + (k - 1) * dc < n:
                        window = tuple((row + t * dr) * n + col + t * dc for t in range(k))
                        index = len(self.windows)
                        self.windows.append(window)
                        for square in window:
                            self.memberships[square].append(index)
        self.weights = [0] + [8 ** (count - 1) for count in range(1, k + 1)]
        # The last value is arbitrary for full windows, which have no empty move.
        self.weight_deltas = [self.weights[c + 1] - self.weights[c] for c in range(k)] + [0]
        # Exceeds every possible nonterminal evaluation, also for large K.
        bound = len(self.windows) + 4 * len(self.lines) * n + n * n + 1
        self.mate = bound * self.weights[k] * 4

    def _check_time(self):
        if time.perf_counter() >= self._deadline:
            raise _SearchTimeout

    def _move_priority(self, position, player, cell):
        if self.use_incremental_ordering:
            return position.priorities[cell], self.centrality[cell], -cell
        attack = defense = 0
        for index in self.memberships[cell]:
            ours = position.counts[player][index]
            theirs = position.counts[3 - player][index]
            if theirs == 0:
                attack += self.weights[ours + 1] - self.weights[ours]
            if ours == 0:
                defense += self.weights[theirs + 1] - self.weights[theirs]
        return attack + defense, self.centrality[cell], -cell

    def _forcing_targets(self, position, player):
        """Map each threat-creating move to DISTINCT subsequent winning squares.

        A live K-2 window has exactly two empty squares. Overlapping windows
        may describe the same pair; bitwise union prevents a false fork.
        """
        targets = {}
        for index in position.forcing_windows[player]:
            mask = position.masks[index]
            first = mask & -mask
            second = mask ^ first
            a, b = first.bit_length() - 1, second.bit_length() - 1
            targets[a] = targets.get(a, 0) | second
            targets[b] = targets.get(b, 0) | first
        return targets

    def _fork_defenses(self, position, player, attacks):
        defenses = None
        for cell, targets in self._forcing_targets(position, 3 - player).items():
            count = targets.bit_count()
            if count < 2:
                continue
            # Occupy the fork square, or remove one of exactly two targets.
            mask = (1 << cell) | (targets if count == 2 else 0)
            defenses = mask if defenses is None else defenses & mask
        if defenses is None:
            return None
        moves = set(attacks)  # A forcing counterattack may change move order.
        while defenses:
            bit = defenses & -defenses
            moves.add(bit.bit_length() - 1)
            defenses ^= bit
        return moves

    def _rank_moves(self, position, player, candidates):
        ranked = []
        for count, cell in enumerate(candidates):
            if count % 16 == 0:
                self._check_time()
            ranked.append((*self._move_priority(position, player, cell), cell))
        ranked.sort(reverse=True)
        return [item[-1] for item in ranked]

    def _adaptive_candidate_limit(self, position, ply):
        """Adaptive candidate width based on K, board density, and search depth.

        Larger K requires more spatial exploration. Empty boards need broader
        search. Deeper plies use fewer candidates to control branching.
        """
        is_root = (ply == 0)
        base = 24 if is_root else 15

        # K adjustment: larger K needs more space exploration
        k_bonus = max(0, (self.win_length - 5) * 2)

        # Density adjustment: emptier boards benefit from wider search
        occupied = self.board_size * self.board_size - len(position.empty)
        density = occupied / (self.board_size * self.board_size)
        density_bonus = int((1.0 - density) * 8)

        # Depth decay: reduce candidates at deeper plies
        depth_factor = max(0.5, 1.0 - ply * 0.08)

        total = int((base + k_bonus + density_bonus) * depth_factor)
        return min(total, len(position.empty))

    def _ordered_moves(self, position, player, ply, preferred=None):
        self._check_time()
        opponent = 3 - player
        tactical = True
        if position.threats[player]:
            candidates = list(position.threats[player])
        elif position.threats[opponent]:
            # All immediate blocks survive the candidate cutoff, even far away.
            candidates = list(position.threats[opponent])
        else:
            candidates = None
            if self.use_fork_defense:
                attacks = self._forcing_targets(position, player)
                candidates = [cell for cell, targets in attacks.items() if targets.bit_count() >= 2]
                if not candidates:
                    candidates = self._fork_defenses(position, player, attacks)
            # With no defense, still return a legal move and let search score it.
            tactical = bool(candidates)
            if not tactical:
                candidates = [cell for cell in position.empty if position.near[cell]]
                if not candidates:
                    candidates = list(position.empty)
        ranked = self._rank_moves(position, player, candidates)
        limit = len(ranked) if tactical else self._adaptive_candidate_limit(position, ply)
        moves = ranked[:limit]
        # Freeze the candidate set BEFORE ordering. A cached move must not
        # change the selective tree whose bounds the transposition table stores.
        if not self.use_move_ordering:
            moves.sort()
        elif preferred in moves:
            moves.remove(preferred)
            moves.insert(0, preferred)
        return moves

    def _search(self, position, depth, alpha, beta, player, ply):
        self._check_time()
        self.stats["nodes"] += 1
        if not position.empty:
            return 0
        if position.threats[player]:
            return self.mate - ply - 1
        if len(position.threats[3 - player]) >= 2:
            # Two distinct winning squares cannot both be occupied in one move.
            return -self.mate + ply + 2
        if depth == 0:
            if self.use_threat_search:
                return self._quiescence(position, alpha, beta, player, ply, self.threat_depth)
            return position.evaluate(player)
        original_alpha = alpha
        key = (position.bitboards[1], position.bitboards[2], player)
        entry = self._table.get(key) if self.use_transposition else None
        preferred = entry[3] if entry else None
        if entry and entry[0] >= depth:
            self.stats["tt_hits"] += 1
            _, value, bound, _ = entry
            if bound == "exact" or (bound == "lower" and value >= beta) or (
                bound == "upper" and value <= alpha
            ):
                self.stats["tt_cutoffs"] += 1
                return value
        best, best_move = -self.mate, None
        for cell in self._ordered_moves(position, player, ply, preferred):
            won = position.change(cell, player, True)
            try:
                value = self.mate - ply - 1 if won else -self._search(
                    position, depth - 1, -beta, -alpha, 3 - player, ply + 1
                )
            finally:
                position.change(cell, player, False)
            if value > best:
                best, best_move = value, cell
            alpha = max(alpha, value)
            if alpha >= beta:
                self.stats["cutoffs"] += 1
                break
        if self.use_transposition and (key in self._table or len(self._table) < 50000):
            bound = "upper" if best <= original_alpha else "lower" if best >= beta else "exact"
            if not entry or entry[0] <= depth:
                self._table[key] = (depth, best, bound, best_move)
        return best

    def _quiescence(self, position, alpha, beta, player, ply, remaining):
        """Extend forced blocks and moves that create an immediate threat."""
        self._check_time()
        self.stats["q_nodes"] += 1
        if not position.empty:
            return 0
        if position.threats[player]:
            return self.mate - ply - 1
        blocks = position.threats[3 - player]
        if len(blocks) >= 2:
            return -self.mate + ply + 2
        attacks = self._forcing_targets(position, player) if not blocks else {}
        defenses = None
        if self.use_fork_defense and not blocks:
            if any(targets.bit_count() >= 2 for targets in attacks.values()):
                return self.mate - ply - 3
            defenses = self._fork_defenses(position, player, attacks)
            if defenses is not None and not defenses:
                return -self.mate + ply + 4
        if remaining == 0:
            return position.evaluate(player)
        forced = bool(blocks) or defenses is not None
        best = -self.mate if forced else position.evaluate(player)
        if not forced:
            if best >= beta:
                return best
            alpha = max(alpha, best)
        if blocks:
            moves = list(blocks)
        else:
            # Generate tactical moves before any quiet-move cutoff. A threat
            # far from the last move must not disappear from quiescence.
            moves = self._rank_moves(position, player, defenses if forced else attacks)
        for cell in moves:
            won = position.change(cell, player, True)
            try:
                value = self.mate - ply - 1 if won else -self._quiescence(
                    position, -beta, -alpha, 3 - player, ply + 1, remaining - 1
                )
            finally:
                position.change(cell, player, False)
            best = max(best, value)
            alpha = max(alpha, value)
            if alpha >= beta:
                break
        return best

    def get_move(self, board, last_opponent_move, time_limit):
        """Return an (int, int) move, retaining the last completed search depth.

        A full board or malformed input raises ValueError: neither has a valid
        protocol move. The judge calls this method only on playable positions.
        last_opponent_move is optional; the complete board is authoritative.
        """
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
                position = _SmoothPosition(self, cells)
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

    def _prepare(self, board, time_limit):
        started = time.perf_counter()
        n = self.board_size
        if len(board) != n or any(len(row) != n for row in board):
            raise ValueError("board shape does not match board_size")
        cells = [value for row in board for value in row]
        if any(type(value) is not int or value not in (0, 1, 2) for value in cells):
            raise ValueError("board entries must be integers 0, 1, or 2")
        if not math.isfinite(time_limit) or time_limit <= 0:
            raise ValueError("time_limit must be positive and finite")
        empty = [cell for cell, value in enumerate(cells) if value == 0]
        if not empty:
            raise ValueError("no legal moves on a full board")
        best_move = max(empty, key=lambda cell: (self.centrality[cell], -cell))
        self.stats = {"depth": 0, "nodes": 0, "cutoffs": 0, "q_nodes": 0,
                      "tt_hits": 0, "tt_cutoffs": 0, "tt_entries": 0, "reason": "fallback"}
        # Clearing per turn also makes mate-distance scores valid: equal
        # bitboards within a single search always have the same ply number.
        self._table.clear()
        self._line_cache.clear()
        # Allow for initialization, unwinding, thread scheduling, and returning.
        reserve = min(0.01, time_limit * 0.25)
        self._deadline = started + max(0.0, time_limit * 0.8 - reserve)
        return started, cells, empty, best_move

    def _search_root(self, position, depth, preferred):
        best_score, best_move = -self.mate, preferred
        alpha, beta = -self.mate, self.mate
        for cell in self._ordered_moves(position, self.player_id, 0, preferred):
            won = position.change(cell, self.player_id, True)
            try:
                score = self.mate - 1 if won else -self._search(
                    position, depth - 1, -beta, -alpha, 3 - self.player_id, 1
                )
            finally:
                position.change(cell, self.player_id, False)
            if score > best_score:
                best_score, best_move = score, cell
            alpha = max(alpha, score)
        return best_score, best_move


class _UCTNode:
    def __init__(self, player):
        self.player = player
        self.visits = 0
        self.value = 0.0  # All values are from the root player's perspective.
        self.children = {}
        self.untried = None


class MCTSAI(GomokuAI):
    """Optional MCTS/UCT agent with bounded tactical rollouts.

    GomokuAI remains the default Minimax submission class. This alternative
    shares only board/evaluation utilities, and makes its decisions by MCTS.
    """

    def __init__(self, player_id, board_size, win_length):
        super().__init__(player_id, board_size, win_length)
        self.exploration = math.sqrt(2.0)
        self.rollout_limit = min(32, 2 * win_length + 4)
        self.use_pattern_eval = False  # Rollouts favor throughput over expensive run scores.
        self._rng = random.Random(0)

    def _select_child(self, node):
        sign = 1 if node.player == self.player_id else -1
        log_visits = math.log(node.visits + 1)

        def uct(item):
            cell, child = item
            if child.visits == 0:
                return (float("inf"), -cell)
            score = sign * child.value / child.visits
            score += self.exploration * math.sqrt(log_visits / child.visits)
            return (score, -cell)

        return max(node.children.items(), key=uct)

    def _rollout(self, position, player, history):
        for _ in range(self.rollout_limit):
            self._check_time()
            if not position.empty:
                return 0.0
            if position.threats[player]:
                return 1.0 if player == self.player_id else -1.0
            if len(position.threats[3 - player]) >= 2:
                return -1.0 if player == self.player_id else 1.0
            blocks = position.threats[3 - player]
            if blocks:
                cell = next(iter(blocks))
            else:
                choices = sorted(cell for cell in position.empty if position.near[cell])
                if not choices:
                    choices = sorted(position.empty)
                sample = self._rng.sample(choices, min(8, len(choices)))
                cell = self._rng.choice(sample) if self._rng.random() < 0.2 else max(
                    sample, key=lambda item: self._move_priority(position, player, item)
                )
            won = position.change(cell, player, True)
            history.append((cell, player))
            if won:
                return 1.0 if player == self.player_id else -1.0
            player = 3 - player
        value = position.evaluate(self.player_id)
        scale = 4 * self.weights[self.win_length - 1]
        # A cutoff supplies a bounded estimate, not a fabricated terminal win.
        return value / (abs(value) + scale)

    def _simulate(self, root, position):
        node = root
        path = [root]
        history = []
        try:
            while True:
                self._check_time()
                if not position.empty:
                    result = 0.0
                    break
                if node.untried is None:
                    node.untried = self._ordered_moves(position, node.player, len(path) - 1)
                expanded = bool(node.untried)
                if expanded:
                    cell = node.untried.pop(0)
                    child = _UCTNode(3 - node.player)
                    node.children[cell] = child
                else:
                    cell, child = self._select_child(node)
                player = node.player
                won = position.change(cell, player, True)
                history.append((cell, player))
                node = child
                path.append(node)
                if won:
                    result = 1.0 if player == self.player_id else -1.0
                    break
                if expanded:
                    result = self._rollout(position, node.player, history)
                    break
            for item in path:
                item.visits += 1
                item.value += result
            self.stats["simulations"] += 1
            self.stats["nodes"] += len(path)
            self.stats["tree_depth"] = max(self.stats["tree_depth"], len(path) - 1)
        finally:
            for cell, player in reversed(history):
                position.change(cell, player, False)

    def get_move(self, board, last_opponent_move, time_limit):
        started, cells, empty, best_move = self._prepare(board, time_limit)
        self.stats.update(simulations=0, tree_depth=0)
        root = None
        try:
            if len(empty) == self.board_size ** 2:
                self.stats["reason"] = "opening"
            elif len(empty) == 1:
                self.stats["reason"] = "only move"
            elif time_limit <= 0.003:
                self.stats["reason"] = "short budget"
            else:
                self._check_time()
                position = _Position(self, cells)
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
                    self._rng.seed(position.bitboards[1] ^ (position.bitboards[2] << 1))
                    root = _UCTNode(self.player_id)
                    while True:
                        self._simulate(root, position)
        except _SearchTimeout:
            pass
        if root:
            visited = [(cell, node) for cell, node in root.children.items() if node.visits]
            if visited:
                best_move, _ = max(visited, key=lambda item: (
                    item[1].visits, item[1].value / item[1].visits, -item[0]
                ))
                self.stats["reason"] = "mcts"
        self.stats["elapsed"] = time.perf_counter() - started
        return divmod(best_move, self.board_size)
