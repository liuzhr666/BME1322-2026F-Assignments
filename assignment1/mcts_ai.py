"""Protocol adapter for the MCTS class shipped in the same assignment folder."""

import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location("_uct_core", Path(__file__).with_name("gomoku_ai.py"))
_core = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_core)
GomokuAI = _core.MCTSAI
NAME = "UCTSearch"
