"""Research-only LIFO undo: restore saved fields instead of recomputing them."""

import time

from gomoku_ai import GomokuAI as SubmittedAI, _Position, _SearchTimeout


class SnapshotPosition(_Position):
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


class SnapshotAI(SubmittedAI):
    """Same public search as v1, changing only its private position constructor."""

    position_class = SnapshotPosition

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
                position = SnapshotPosition(self, cells)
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


VARIANTS = {"baseline": SubmittedAI, "snapshot": SnapshotAI}
