"""CLI conveniences and real Tk interaction regressions."""

import contextlib
import io
import tempfile
import time
import tkinter as tk
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from ai_profiles import BUILTIN_AI, PROFILES, ROOT, resolve_ai
from gui import GomokuApp
from records import load_record, save_record
import main


class ProfileTests(unittest.TestCase):
    def test_cli_and_gui_share_builtins_and_keep_external_paths(self):
        for name, (label, filename) in BUILTIN_AI.items():
            self.assertEqual(resolve_ai(name.upper()), PROFILES[label])
            self.assertEqual(resolve_ai(name), ROOT / filename)
            self.assertTrue(resolve_ai(name).is_file())
        self.assertEqual(resolve_ai("other ai.py"), Path("other ai.py"))


class CLIConvenienceTests(unittest.TestCase):
    def run_cli(self, args, answers=()):
        output = io.StringIO()
        with patch("builtins.input", side_effect=answers), contextlib.redirect_stdout(output):
            code = main.main(args)
        return code, output.getvalue()

    def test_help_documents_commands_defaults_and_profiles(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output), self.assertRaises(SystemExit) as raised:
            main.main(["--help"])
        self.assertEqual(raised.exception.code, 0)
        for text in ("人人", "default: 15", "--save-record", "pvs", "mcts"):
            self.assertIn(text, output.getvalue())

    def test_interactive_help_board_and_quoted_save_do_not_consume_turn(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "中文 棋谱.json"
            code, output = self.run_cli(
                ["--mode", "hvh", "--board", "5", "--win", "3"],
                ["help", "board", "0 0", f'save "{path}"', "q"],
            )
            self.assertEqual(code, 0)
            self.assertEqual(load_record(path)["moves"], [[0, 0]])
        self.assertIn("已保存棋谱", output)
        self.assertIn("当前棋盘 5×5", output)

    def test_save_failure_does_not_end_human_turn(self):
        with tempfile.TemporaryDirectory() as directory:
            missing = Path(directory) / "missing" / "record.json"
            code, output = self.run_cli(
                ["--mode", "hvh", "--board", "5", "--win", "3"],
                [f"save {missing}", "q"],
            )
        self.assertEqual(code, 0)
        self.assertIn("保存失败", output)
        self.assertIn("Game cancelled", output)

    def test_auto_save_on_finished_cancelled_and_forfeited_games(self):
        cases = (
            (["--mode", "hvh"], ["0 0", "1 0", "0 1", "1 1", "0 2"], None, 5, 0),
            (["--mode", "hvh"], ["0 0", "q"], None, 1, 0),
            (["--mode", "ava"], [], ((True, 0), 0.001, None), 0, 1),
        )
        with tempfile.TemporaryDirectory() as directory:
            for index, (args, answers, result, count, expected) in enumerate(cases):
                with self.subTest(index=index):
                    path = Path(directory) / f"record-{index}.json"
                    extra = ["--board", "5", "--win", "3", "--save-record", str(path)]
                    if result is None:
                        code, _ = self.run_cli(args + extra, answers)
                    else:
                        with patch.object(main, "call_get_move", return_value=result):
                            code, _ = self.run_cli(args + extra)
                    self.assertEqual(code, expected)
                    self.assertEqual(len(load_record(path)["moves"]), count)

    def test_pvs_short_name_loads_through_protocol(self):
        code, output = self.run_cli(
            ["--mode", "hva", "--human", "white", "--board", "5", "--win", "3",
             "--ai-black", "pvs", "--time", "0.05"], ["q"],
        )
        self.assertEqual(code, 0)
        self.assertIn("->", output)
        self.assertIn("Game cancelled", output)

    def test_gui_rejects_cli_only_auto_save(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as raised:
            main.main(["--gui", "--save-record", "record.json"])
        self.assertEqual(raised.exception.code, 2)


class GUIConvenienceTests(unittest.TestCase):
    def setUp(self):
        self.root = tk.Tk()
        self.root.withdraw()
        args = SimpleNamespace(mode="hvh", human="black", board=5, win=3, time=0.1,
                               ai_black=ROOT / "gomoku_ai.py", ai_white=ROOT / "gomoku_ai.py")
        self.app = GomokuApp(self.root, args)
        self.root.update_idletasks()

    def tearDown(self):
        self.app.close()

    def event(self, row, col):
        x, y, step = self.app._metrics()
        return SimpleNamespace(x=x + col * step, y=y + row * step)

    def test_mode_and_color_disable_unused_setup_controls(self):
        self.assertEqual(str(self.app.human_combo["state"]), "disabled")
        self.assertTrue(all(str(combo["state"]) == "disabled" for combo in self.app.ai_combos.values()))
        self.app.mode.set("人机对战")
        self.assertEqual(str(self.app.ai_combos[1]["state"]), "disabled")
        self.assertEqual(str(self.app.ai_combos[2]["state"]), "readonly")
        self.app.human.set("白棋后手")
        self.assertEqual(str(self.app.ai_combos[1]["state"]), "readonly")
        self.assertEqual(str(self.app.ai_combos[2]["state"]), "disabled")
        self.app.mode.set("机机对战")
        self.assertTrue(all(str(combo["state"]) == "readonly" for combo in self.app.ai_combos.values()))

    def test_pvs_and_external_path_controls(self):
        self.app.mode.set("机机对战")
        self.app.profile[1].set("PVS（搜索对照）")
        self.assertEqual(Path(self.app.paths[1].get()), ROOT / "pvs_ai.py")
        self.assertFalse(self.app.path_rows[1].grid_info())
        self.app.profile[1].set("外部 AI 文件")
        self.assertTrue(self.app.path_rows[1].grid_info())
        self.app.mode.set("人人对战")
        self.assertFalse(self.app.path_rows[1].grid_info())

    def test_status_uses_actual_builtin_ai_names_for_both_colors(self):
        self.app.mode.set("机机对战")
        with patch.object(self.app, "_schedule_turn"):
            for label, path in PROFILES.items():
                if path is None:
                    continue
                with self.subTest(label=label):
                    self.app.profile[1].set(label)
                    self.app.new_game()
                    self.assertIsNotNone(self.app.players[1][0])
                    self.assertEqual(self.app.status.get(), f"黑棋 · {label} · 准备思考…")
                    self.app.pending = True
                    self.app._thinking_started = time.perf_counter()
                    self.app._refresh()
                    self.assertEqual(self.app.status.get(), f"黑棋 · {label} · 思考中…")
                    self.app.pending = False
                    self.app._thinking_started = None
                    self.app._place((0, 0), 0.001)
                    self.assertEqual(self.app.status.get(), "白棋 · Alpha-Beta（v2 快照版） · 准备思考…")

    def test_status_tracks_humans_and_keeps_current_game_names(self):
        self.app.mode.set("人机对战")
        self.app.profile[2].set("MCTS / UCT")
        with patch.object(self.app, "_schedule_turn"):
            self.app.new_game()
            self.assertEqual(self.app.status.get(), "黑棋 · 人类 · 等待落子")
            self.app._place((0, 0), None)
            self.assertEqual(self.app.status.get(), "白棋 · MCTS / UCT · 准备思考…")
            self.app.profile[2].set("PVS（搜索对照）")
            self.app.human.set("白棋后手")
            self.app._refresh()
            self.assertEqual(self.app.status.get(), "白棋 · MCTS / UCT · 准备思考…")
            self.app.toggle_pause()
            self.assertEqual(self.app.status.get(), "白棋 · MCTS / UCT · 已暂停")
            self.app.new_game()
            self.app._place((0, 0), 0.001)
            self.assertEqual(self.app.status.get(), "白棋 · 人类 · 等待落子")

    def test_external_ai_names_identify_the_loaded_file(self):
        self.app.mode.set("机机对战")
        self.app.profile[1].set("外部 AI 文件")
        with tempfile.TemporaryDirectory() as directory, patch.object(self.app, "_schedule_turn"):
            for filename, declared, expected in (
                ("unnamed.py", "", "外部 AI（unnamed.py）"),
                ("named.py", 'NAME = "My Strategy"\n', "My Strategy（named.py）"),
            ):
                with self.subTest(filename=filename):
                    path = Path(directory) / filename
                    path.write_text(declared + "class GomokuAI:\n"
                                    "    def __init__(self, *args): pass\n", encoding="utf-8")
                    self.app.paths[1].set(str(path))
                    self.app.new_game()
                    self.assertEqual(self.app.players[1][1], expected)
                    self.assertEqual(self.app.status.get(), f"黑棋 · {expected} · 准备思考…")
            self.app.paths[1].set(str(ROOT / "pvs_ai.py"))
            self.app.new_game()
            self.assertEqual(self.app.status.get(), "黑棋 · PVS（搜索对照） · 准备思考…")

    def test_winner_status_uses_the_game_participant_not_next_settings(self):
        self.app.mode.set("机机对战")
        self.app.profile[1].set("PVS（搜索对照）")
        with patch.object(self.app, "_schedule_turn"):
            self.app.new_game()
            self.app.profile[1].set("随机 AI")
            for move in ((0, 0), (1, 0), (0, 1), (1, 1), (0, 2)):
                self.app._place(move, 0.001)
        self.assertEqual(self.app.game.winner, 1)
        self.assertEqual(self.app.status.get(), "黑棋 · PVS（搜索对照） 获胜 · 共 5 手")

    def test_preview_only_shows_legal_human_moves(self):
        event = self.event(0, 0)
        self.app._on_motion(event)
        self.assertEqual(self.app._hover_cell, (0, 0))
        self.assertEqual(len(self.app.canvas.find_withtag("preview")), 1)
        self.app._on_click(event)
        self.app._on_motion(event)
        self.assertFalse(self.app.canvas.find_withtag("preview"))
        self.app.toggle_pause()
        self.app._on_motion(self.event(0, 1))
        self.assertFalse(self.app.canvas.find_withtag("preview"))
        self.app.toggle_pause()
        self.app._on_motion(self.event(-1, 0))
        self.assertFalse(self.app.canvas.find_withtag("preview"))

    def test_move_numbers_keep_last_move_and_stones(self):
        self.app._on_click(self.event(0, 0))
        self.app._on_click(self.event(1, 0))
        self.app.show_numbers.set(True)
        self.app._draw_board()
        self.assertEqual(len(self.app.canvas.find_withtag("number")), 2)
        self.assertEqual(len(self.app.canvas.find_withtag("stone")), 2)
        self.assertEqual(len(self.app.canvas.find_withtag("last")), 1)

    def test_minimum_window_keeps_status_and_controls_visible(self):
        self.root.deiconify()
        self.root.geometry("960x760")
        self.app.mode.set("机机对战")
        for player in (1, 2):
            self.app.profile[player].set("外部 AI 文件")
        self.root.update()
        self.root.update_idletasks()
        right = self.root.winfo_rootx() + self.root.winfo_width()
        bottom = self.root.winfo_rooty() + self.root.winfo_height()
        for widget in (self.app.status_label, self.app.detail_label,
                       self.app.pause_button, *self.app.replay_buttons.values()):
            with self.subTest(widget=str(widget)):
                self.assertTrue(widget.winfo_ismapped())
                self.assertGreater(widget.winfo_height(), 1)
                self.assertLessEqual(widget.winfo_rooty() + widget.winfo_height(), bottom)
                self.assertLessEqual(widget.winfo_rootx() + widget.winfo_width(), right)
        self.assertGreater(self.app._metrics()[2], 0)

    def test_activity_and_restart_stop_progress(self):
        self.app.pending = True
        self.app._thinking_started = time.perf_counter() - 0.25
        self.app._refresh()
        self.assertTrue(self.app._activity_running)
        self.assertIn("预算 0.1 秒", self.app.thinking.get())
        self.app.new_game()
        self.assertFalse(self.app._activity_running)
        self.assertEqual(self.app.thinking.get(), "")

    def test_replay_buttons_boundaries_and_single_redraw(self):
        self.assertTrue(all(str(button["state"]) == "disabled" for button in self.app.replay_buttons.values()))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "replay.json"
            save_record(path, 5, 3, [(0, 0), (1, 0), (0, 1)])
            self.app.load_replay(path)
        self.assertEqual(str(self.app.replay_buttons[-1]["state"]), "disabled")
        self.assertEqual(str(self.app.replay_buttons[1]["state"]), "normal")
        with patch.object(self.app, "_draw_board", wraps=self.app._draw_board) as draw:
            self.app.step_replay(3)
        self.assertEqual(draw.call_count, 1)
        self.assertEqual(self.app.game.move_count, 3)
        self.assertEqual(str(self.app.replay_buttons[1]["state"]), "disabled")
        self.assertEqual(str(self.app.pause_button["state"]), "disabled")

    def test_shortcuts_preserve_editing_and_jump_in_replay(self):
        event = SimpleNamespace(widget=self.app.path_entries[1])
        self.app._shortcut(event, self.app.toggle_pause)
        self.assertFalse(self.app.paused)
        self.app._shortcut(SimpleNamespace(widget=self.app.canvas), self.app.toggle_pause)
        self.assertTrue(self.app.paused)
        self.root.deiconify()
        self.root.update()
        self.app.pause_button.focus_force()
        self.root.update()
        self.app.pause_button.event_generate("<space>")
        self.assertFalse(self.app.paused)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "replay.json"
            save_record(path, 5, 3, [(0, 0), (1, 0), (0, 1)])
            self.app.load_replay(path)
        self.app._replay_shortcut(SimpleNamespace(widget=self.app.canvas), 1)
        self.assertEqual(self.app.replay_index, 1)
        self.app.step_replay(2)
        self.app.history.selection_set(self.app.history.get_children()[0])
        self.app._jump_to_history(None)
        self.assertEqual(self.app.replay_index, 1)

    def test_forfeit_status_is_not_reported_as_a_board_win(self):
        self.app._results.put((self.app._generation, 1, (True, 0), 0.001, None))
        self.app._poll_results()
        self.assertEqual(self.app.game.winner, 2)
        self.assertIn("协议判负", self.app.status.get())
        self.assertEqual(str(self.app.pause_button["state"]), "disabled")


if __name__ == "__main__":
    unittest.main(verbosity=2)
