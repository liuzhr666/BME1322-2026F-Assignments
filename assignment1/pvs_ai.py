"""Experimental Principal Variation Search using the default AI's heuristics."""

from gomoku_ai import GomokuAI


class GomokuAI(GomokuAI):
    """PVS variant for controlled comparison; the default AI remains unchanged."""

    def _search(self, position, depth, alpha, beta, player, ply):
        self._check_time()
        self.stats["nodes"] += 1
        self.stats.setdefault("pvs_researches", 0)
        if not position.empty:
            return 0
        if position.threats[player]:
            return self.mate - ply - 1
        if len(position.threats[3 - player]) >= 2:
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
        moves = self._ordered_moves(position, player, ply, preferred)
        for index, cell in enumerate(moves):
            won = position.change(cell, player, True)
            try:
                if won:
                    value = self.mate - ply - 1
                elif index == 0:
                    value = -self._search(position, depth - 1, -beta, -alpha,
                                          3 - player, ply + 1)
                else:
                    value = -self._search(position, depth - 1, -alpha - 1, -alpha,
                                          3 - player, ply + 1)
                    if alpha < value < beta:
                        self.stats["pvs_researches"] += 1
                        value = -self._search(position, depth - 1, -beta, -alpha,
                                              3 - player, ply + 1)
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

    def _search_root(self, position, depth, preferred):
        best_score, best_move = -self.mate, preferred
        alpha, beta = -self.mate, self.mate
        moves = self._ordered_moves(position, self.player_id, 0, preferred)
        for index, cell in enumerate(moves):
            won = position.change(cell, self.player_id, True)
            try:
                if won:
                    score = self.mate - 1
                elif index == 0:
                    score = -self._search(position, depth - 1, -beta, -alpha,
                                          3 - self.player_id, 1)
                else:
                    score = -self._search(position, depth - 1, -alpha - 1, -alpha,
                                          3 - self.player_id, 1)
                    if alpha < score < beta:
                        self.stats["pvs_researches"] += 1
                        score = -self._search(position, depth - 1, -beta, -alpha,
                                              3 - self.player_id, 1)
            finally:
                position.change(cell, self.player_id, False)
            if score > best_score:
                best_score, best_move = score, cell
            alpha = max(alpha, score)
        return best_score, best_move
