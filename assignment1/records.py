"""Portable JSON move records, validated by replaying the game rules."""

import json
from pathlib import Path

from gomoku_game import GomokuGame


def validate_record(data):
    if not isinstance(data, dict) or type(data.get("version")) is not int or data.get("version") != 1:
        raise ValueError("unsupported record format (expected version 1)")
    game = GomokuGame(data.get("board_size"), data.get("win_length"))
    moves = data.get("moves")
    if not isinstance(moves, list) or len(moves) > game.board_size ** 2:
        raise ValueError("invalid move list")
    for move in moves:
        if not isinstance(move, (tuple, list)):
            raise ValueError("each move must contain two coordinates")
        game.play(tuple(move))
    return {"version": 1, "board_size": game.board_size, "win_length": game.win_length,
            "moves": [list(move) for move in moves]}


def save_record(path, board_size, win_length, moves):
    data = validate_record({"version": 1, "board_size": board_size,
                            "win_length": win_length, "moves": list(moves)})
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def load_record(path):
    return validate_record(json.loads(Path(path).read_text(encoding="utf-8")))
