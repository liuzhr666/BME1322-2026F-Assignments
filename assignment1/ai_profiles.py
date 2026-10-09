"""Built-in AI choices shared by the CLI and GUI."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent
BUILTIN_AI = {
    "alpha-beta": ("Alpha-Beta（v2 快照版）", "gomoku_ai.py"),
    "pvs": ("PVS（搜索对照）", "pvs_ai.py"),
    "mcts": ("MCTS / UCT", "mcts_ai.py"),
    "defensive": ("防守型基线", "defensive_ai.py"),
    "random": ("随机 AI", "random_ai.py"),
}
PROFILES = {label: ROOT / filename for label, filename in BUILTIN_AI.values()}
PROFILES["外部 AI 文件"] = None


def resolve_ai(value):
    name = str(value).lower()
    if name in BUILTIN_AI:
        return ROOT / BUILTIN_AI[name][1]
    return Path(value).expanduser()
