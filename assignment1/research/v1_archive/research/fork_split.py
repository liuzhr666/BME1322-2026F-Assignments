"""Split the submission's combined fork switch without editing its source.

Attack: prioritize own forks and recognize their three-ply quiescence win.
Prevention: restrict responses to prospective opponent forks and recognize
the corresponding no-defense loss. Immediate wins/blocks, ordinary forcing
counterattacks and the shared threat extension remain in every variant.
"""

from gomoku_ai import GomokuAI as SubmittedAI


class SplitForkAI(SubmittedAI):
    def __init__(self, player_id, board_size, win_length):
        super().__init__(player_id, board_size, win_length)
        self.use_fork_attack = True
        self.use_fork_prevention = True

    def _ordered_moves(self, position, player, ply, preferred=None):
        self._check_time()
        opponent = 3 - player
        tactical = True
        if position.threats[player]:
            candidates = list(position.threats[player])
        elif position.threats[opponent]:
            candidates = list(position.threats[opponent])
        else:
            candidates = None
            attack = self.use_fork_defense and self.use_fork_attack
            prevention = self.use_fork_defense and self.use_fork_prevention
            if attack or prevention:
                attacks = self._forcing_targets(position, player)
                if attack:
                    candidates = [cell for cell, targets in attacks.items()
                                  if targets.bit_count() >= 2]
                if not candidates and prevention:
                    candidates = self._fork_defenses(position, player, attacks)
            tactical = bool(candidates)
            if not tactical:
                candidates = [cell for cell in position.empty if position.near[cell]]
                if not candidates:
                    candidates = list(position.empty)
        ranked = self._rank_moves(position, player, candidates)
        limit = len(ranked) if tactical else self._adaptive_candidate_limit(position, ply)
        moves = ranked[:limit]
        if not self.use_move_ordering:
            moves.sort()
        elif preferred in moves:
            moves.remove(preferred)
            moves.insert(0, preferred)
        return moves

    def _quiescence(self, position, alpha, beta, player, ply, remaining):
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
            if self.use_fork_attack and any(
                targets.bit_count() >= 2 for targets in attacks.values()
            ):
                return self.mate - ply - 3
            if self.use_fork_prevention:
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
        moves = list(blocks) if blocks else self._rank_moves(
            position, player, defenses if forced else attacks
        )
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


class AttackOnlyAI(SplitForkAI):
    def __init__(self, player_id, board_size, win_length):
        super().__init__(player_id, board_size, win_length)
        self.use_fork_prevention = False


class PreventionOnlyAI(SplitForkAI):
    def __init__(self, player_id, board_size, win_length):
        super().__init__(player_id, board_size, win_length)
        self.use_fork_attack = False


class NeitherAI(SplitForkAI):
    def __init__(self, player_id, board_size, win_length):
        super().__init__(player_id, board_size, win_length)
        self.use_fork_attack = self.use_fork_prevention = False


VARIANTS = {
    "both": SplitForkAI,
    "attack_only": AttackOnlyAI,
    "prevention_only": PreventionOnlyAI,
    "neither": NeitherAI,
}
