"""Independent, seeded trajectory sampling; no measured AI chooses presets."""

import random
from collections import Counter, defaultdict
from functools import lru_cache

import arena
from gomoku_game import GomokuGame

ROLES = ("none", "own_only", "opponent_only", "both")
POLICY = {
    "name": "one_ply_windows_with_uniform_exploration",
    "exploration": 0.25,
    "top_choices": 8,
    "min_plies": {"9": 12, "15": 20},
    "max_plies": {"9": 48, "15": 64},
    "max_trajectories": 10000,
    "one_preset_per_trajectory": True,
}


@lru_cache(maxsize=None)
def windows(n, k):
    output = []
    for r in range(n):
        for c in range(n):
            for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
                if 0 <= r + (k - 1) * dr < n and 0 <= c + (k - 1) * dc < n:
                    output.append(tuple((r + i * dr) * n + c + i * dc for i in range(k)))
    return tuple(output)


def window_tactics(board, k):
    """Plain window enumeration, separate from AI incremental fields."""
    n = len(board)
    cells = [v for row in board for v in row]
    wins = {1: set(), 2: set()}
    targets = {1: defaultdict(set), 2: defaultdict(set)}
    for window in windows(n, k):
        values = [cells[c] for c in window]
        empty = [c for c in window if cells[c] == 0]
        if len(empty) not in (1, 2):
            continue
        for player in (1, 2):
            if 3 - player in values:
                continue
            if len(empty) == 1:
                wins[player].add(empty[0])
            else:
                a, b = empty
                targets[player][a].add(b)
                targets[player][b].add(a)
    return {
        "immediate": [sorted(wins[p]) for p in (1, 2)],
        "forks": [sorted(c for c, ts in targets[p].items() if len(ts) >= 2) for p in (1, 2)],
    }


def brute_tactics(board, k):
    """Check forks by actually placing each stone and enumerating winning moves."""
    n = len(board)
    work = [row[:] for row in board]
    empty = [(r, c) for r in range(n) for c in range(n) if work[r][c] == 0]

    def winning(player):
        result = []
        for r, c in empty:
            if work[r][c]:
                continue
            work[r][c] = player
            if arena.check_win(work, r, c, player, k):
                result.append(r * n + c)
            work[r][c] = 0
        return result

    immediate = [winning(p) for p in (1, 2)]
    if any(immediate):
        raise ValueError("brute fork comparison requires no existing immediate win")
    forks = []
    for player in (1, 2):
        found = []
        for r, c in empty:
            work[r][c] = player
            if len(winning(player)) >= 2:
                found.append(r * n + c)
            work[r][c] = 0
        forks.append(found)
    return {"immediate": immediate, "forks": forks}


def role_of(tactics, player):
    own = bool(tactics["forks"][player - 1])
    other = bool(tactics["forks"][2 - player])
    return "both" if own and other else (
        "own_only" if own else "opponent_only" if other else "none"
    )


def canonical_key(n, k, board):
    """Deduplicate geometric equivalents; do not swap stone colors."""
    forms = []
    work = [row[:] for row in board]
    for _ in range(4):
        forms.append(tuple(v for row in work for v in row))
        forms.append(tuple(v for row in work for v in row[::-1]))
        work = [list(row) for row in zip(*work[::-1])]
    return n, k, min(forms)


def policy_move(game, rng):
    """One-ply window ranking, not minimax or any of the four tested variants."""
    n, k, player = game.board_size, game.win_length, game.current_player
    board = game.board
    tactics = window_tactics(board, k)
    wins = tactics["immediate"][player - 1]
    blocks = tactics["immediate"][2 - player]
    empty = [r * n + c for r in range(n) for c in range(n) if board[r][c] == 0]
    if wins or blocks:
        cell = rng.choice(wins or blocks)
    elif rng.random() < POLICY["exploration"]:
        cell = rng.choice(empty)
    else:
        cells = [v for row in board for v in row]
        scores = dict.fromkeys(empty, 0)
        for window in windows(n, k):
            values = [cells[c] for c in window]
            own, other = values.count(player), values.count(3 - player)
            value = (4 ** own if not other else 0) + (3 ** other if not own else 0)
            for c in window:
                if c in scores:
                    scores[c] += value
        # Random tie-breaking is seeded, including the empty-board opening.
        ranked = sorted(empty, key=lambda c: (scores[c], rng.random()), reverse=True)
        cell = rng.choice(ranked[:POLICY["top_choices"]])
    return divmod(cell, n)


def make_cases(seed, per_color, configs=((9, 4), (15, 5)), excluded=()):
    seen = set(excluded)
    cases = []
    attempts = {}
    for n, k in configs:
        counts = Counter()
        for trajectory in range(POLICY["max_trajectories"]):
            source_seed = seed + n * 100000 + k * 1000 + trajectory
            rng = random.Random(source_seed)
            game = GomokuGame(n, k)
            opening = []
            for _ in range(POLICY["max_plies"][str(n)]):
                opening.append(policy_move(game, rng))
                game.play(opening[-1])
                if game.finished:
                    break
                if game.move_count < POLICY["min_plies"][str(n)]:
                    continue
                tactics = window_tactics(game.board, k)
                if any(tactics["immediate"]):
                    continue
                role = role_of(tactics, game.current_player)
                stratum = role, game.current_player
                key = canonical_key(n, k, game.board)
                if counts[stratum] >= per_color or key in seen:
                    continue
                cases.append({
                    "id": f"{n}_{k}_{role}_p{game.current_player}_{counts[stratum]}",
                    "N": n, "K": k, "family": role, "player": game.current_player,
                    "trajectory": trajectory, "seed": source_seed,
                    "opening": opening, "board": [row[:] for row in game.board],
                    "tactics": tactics,
                })
                counts[stratum] += 1
                seen.add(key)
                break
            if all(counts[role, player] == per_color for role in ROLES for player in (1, 2)):
                attempts[f"{n},{k}"] = trajectory + 1
                break
        else:
            raise RuntimeError(f"trajectory quotas not filled for ({n},{k}): {dict(counts)}")
    return cases, attempts
