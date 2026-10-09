"""Generalized Gomoku rules, independent of the interface and AI."""

DIRECTIONS = ((0, 1), (1, 0), (1, 1), (1, -1))


class GomokuGame:
    def __init__(self, board_size=15, win_length=5):
        if type(board_size) is not int or type(win_length) is not int:
            raise ValueError("board_size and win_length must be integers")
        if not 3 <= win_length <= board_size:
            raise ValueError("require 3 <= win_length <= board_size")
        self.board_size = board_size
        self.win_length = win_length
        self.board = [[0] * board_size for _ in range(board_size)]
        self.current_player = 1
        self.last_moves = {1: None, 2: None}
        self.move_count = 0
        self.winner = None  # None: ongoing; 0: draw; 1/2: winning color.

    @property
    def finished(self):
        return self.winner is not None

    def validate_move(self, move):
        if self.finished:
            raise ValueError("the game has already finished")
        if not isinstance(move, tuple) or len(move) != 2:
            raise ValueError("move must be a (row, col) tuple")
        row, col = move
        if type(row) is not int or type(col) is not int:
            raise ValueError("coordinates must be integers")
        if not (0 <= row < self.board_size and 0 <= col < self.board_size):
            raise ValueError("coordinates are outside the board")
        if self.board[row][col] != 0:
            raise ValueError("this square is occupied")

    def play(self, move):
        self.validate_move(move)
        row, col = move
        player = self.current_player
        self.board[row][col] = player
        self.last_moves[player] = move
        self.move_count += 1
        if self.check_win(row, col, player):
            self.winner = player
        elif self.move_count == self.board_size ** 2:
            self.winner = 0
        else:
            self.current_player = 3 - player
        return self.winner

    def check_win(self, row, col, player):
        if self.board[row][col] != player:
            return False
        n = self.board_size
        for dr, dc in DIRECTIONS:
            count = 1
            for sign in (-1, 1):
                r, c = row + sign * dr, col + sign * dc
                while 0 <= r < n and 0 <= c < n and self.board[r][c] == player:
                    count += 1
                    r, c = r + sign * dr, c + sign * dc
            if count >= self.win_length:
                return True
        return False

    def render(self):
        symbols = ".XO"
        lines = ["    " + " ".join(f"{col:2}" for col in range(self.board_size))]
        for row, values in enumerate(self.board):
            lines.append(f"{row:3} " + " ".join(f"{symbols[value]:>2}" for value in values))
        return "\n".join(lines)
