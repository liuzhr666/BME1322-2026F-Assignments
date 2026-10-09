"""Independent greedy baseline: take wins, block losses, then score open runs."""

import time

NAME = "ThreatGreedy"
DIRECTIONS = ((0, 1), (1, 0), (1, 1), (1, -1))


class GomokuAI:
    def __init__(self, player_id, board_size, win_length):
        if player_id not in (1, 2) or not 3 <= win_length <= board_size:
            raise ValueError("invalid player or board configuration")
        self.player_id = player_id
        self.board_size = board_size
        self.win_length = win_length

    def _score(self, board, row, col, player):
        score, winning = 0, False
        n, k = self.board_size, self.win_length
        for dr, dc in DIRECTIONS:
            count, ends = 1, 0
            for sign in (-1, 1):
                r, c = row + sign * dr, col + sign * dc
                while 0 <= r < n and 0 <= c < n and board[r][c] == player:
                    count += 1
                    r, c = r + sign * dr, c + sign * dc
                ends += int(0 <= r < n and 0 <= c < n and board[r][c] == 0)
            winning |= count >= k
            score += (8 ** (min(count, k) - 1)) * ends
        return winning, score

    def get_move(self, board, last_opponent_move, time_limit):
        deadline = time.perf_counter() + max(0, time_limit * 0.7 - 0.005)
        n = self.board_size
        empty = [(r, c) for r in range(n) for c in range(n) if board[r][c] == 0]
        if not empty:
            raise ValueError("full board")
        move = min(empty, key=lambda rc: (abs(2 * rc[0] - n + 1) + abs(2 * rc[1] - n + 1), rc))
        best = (-1, -1, -10 * n)
        for row, col in empty:
            if time.perf_counter() >= deadline:
                break
            win, attack = self._score(board, row, col, self.player_id)
            if win:
                return row, col
            block, defense = self._score(board, row, col, 3 - self.player_id)
            center = -abs(2 * row - n + 1) - abs(2 * col - n + 1)
            rank = (int(block), attack + defense, center)
            if rank > best:
                best, move = rank, (row, col)
        return move
