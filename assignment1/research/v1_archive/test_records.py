"""Record acceptance checks using real Tk widgets and temporary JSON files."""

import copy
import json
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import tkinter as tk
from tkinter import ttk

from gui import GomokuApp
from records import load_record, save_record, validate_record

ROOT = Path(__file__).resolve().parent
PARTIAL = [(0, 0), (1, 0), (0, 1)]
BLACK_WIN = PARTIAL + [(1, 1), (0, 2)]
WHITE_WIN = [(4, 0), (0, 0), (4, 2), (0, 1), (3, 4), (0, 2)]
OVERLINE = [(0, 0), (8, 0), (0, 1), (8, 2), (0, 3), (8, 4),
            (0, 4), (7, 1), (0, 5), (7, 3), (0, 2)]
DRAW_BLACK = [(r, c) for r in range(5) for c in range(5) if (r + 2 * c) % 4 < 2]
DRAW_WHITE = [(r, c) for r in range(5) for c in range(5) if (r + 2 * c) % 4 >= 2]
DRAW = [move for pair in zip(DRAW_BLACK, DRAW_WHITE) for move in pair] + DRAW_BLACK[-1:]
FINISHED = (
    ("black", 5, 3, BLACK_WIN, 1),
    ("white", 5, 3, WHITE_WIN, 2),
    ("overline", 9, 4, OVERLINE, 1),
    ("draw", 5, 3, DRAW, 0),
)


def record_data(moves=PARTIAL, n=5, k=3):
    return {"version": 1, "board_size": n, "win_length": k,
            "moves": [list(move) for move in moves]}


class RecordStorageTests(unittest.TestCase):
    def test_empty_partial_and_finished_roundtrips_with_chinese_paths(self):
        cases = (("empty", 5, 3, [], None), ("partial", 5, 3, PARTIAL, None)) + FINISHED
        with tempfile.TemporaryDirectory() as directory:
            for name, n, k, moves, _ in cases:
                with self.subTest(name=name):
                    path = Path(directory) / f"中文 棋谱 {name}.json"
                    save_record(path, n, k, moves)
                    self.assertEqual(load_record(path), record_data(moves, n, k))
                    self.assertFalse(path.read_bytes().startswith(b"\xef\xbb\xbf"))

    def test_roundtrip_all_88_course_rule_configurations(self):
        count = 0
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rules.json"
            for n in range(5, 16):
                for k in range(3, n + 1):
                    with self.subTest(n=n, k=k):
                        save_record(path, n, k, PARTIAL)
                        self.assertEqual(load_record(path), record_data(PARTIAL, n, k))
                        count += 1
        self.assertEqual(count, 88)

    def test_validation_normalizes_tuples_without_mutating_input(self):
        data = record_data()
        data["moves"] = [tuple(move) for move in data["moves"]]
        before = copy.deepcopy(data)
        self.assertEqual(validate_record(data), record_data())
        self.assertEqual(data, before)

    def test_invalid_schema_and_rule_types_are_rejected(self):
        invalid = [None, [], "record", {}, {"version": 1}]
        for field, values in (
            ("version", (None, True, 0, 2, 1.0, "1")),
            ("board_size", (None, True, 0, -1, 2, 5.0, "5")),
            ("win_length", (None, True, 0, 2, 6, 3.0, "3")),
            ("moves", (None, {}, "moves", ())),
        ):
            for value in values:
                invalid.append({**record_data(), field: value})
        for data in invalid:
            with self.subTest(data=data), self.assertRaises(ValueError):
                validate_record(data)

    def test_illegal_coordinates_and_post_win_moves_are_rejected(self):
        cases = [
            [[0, 0], [0, 0]], [[-1, 0]], [[5, 0]], [[0, 5]],
            [[True, 0]], [[0, False]], [[0.0, 0]], [["0", 0]],
            [[None, 0]], [[]], [[0]], [[0, 0, 0]], [None], [0],
            [{"row": 0, "col": 0}], [[[], 0]],
            [list(move) for move in BLACK_WIN] + [[2, 2]],
            [[0, 0]] * 26,
        ]
        for moves in cases:
            with self.subTest(moves=moves), self.assertRaises(ValueError):
                validate_record({**record_data(), "moves": moves})

    def test_bad_json_and_non_utf8_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "invalid.json"
            for content in (b"", b"{", b"null", b"[]", b"\xff\xfe"):
                with self.subTest(content=content):
                    path.write_bytes(content)
                    with self.assertRaises(ValueError):
                        load_record(path)

    def test_validation_failure_does_not_overwrite_an_existing_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "existing.json"
            save_record(path, 5, 3, PARTIAL)
            before = path.read_bytes()
            with self.assertRaises(ValueError):
                save_record(path, 5, 3, [(0, 0), (0, 0)])
            self.assertEqual(path.read_bytes(), before)

    def test_missing_parent_raises_a_file_error(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(OSError):
                save_record(Path(directory) / "missing" / "record.json", 5, 3, PARTIAL)

    def test_repository_example_records_are_loadable(self):
        paths = sorted((ROOT / "examples").glob("*.json"))
        self.assertTrue(paths)
        for path in paths:
            with self.subTest(path=path.name):
                data = load_record(path)
                self.assertEqual(data, json.loads(path.read_text(encoding="utf-8")))


class RecordGUITests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = tk.Tk()
        self.root.withdraw()
        args = SimpleNamespace(mode="hvh", human="black", board=5, win=3, time=0.05,
                               ai_black=ROOT / "gomoku_ai_v2.py",
                               ai_white=ROOT / "gomoku_ai_v2.py")
        self.app = GomokuApp(self.root, args)
        self.addCleanup(self.app.close)

    def path(self, name="中文 棋谱.json"):
        return Path(self.directory.name) / name

    def button(self, label):
        widgets = [self.root]
        while widgets:
            widget = widgets.pop()
            if isinstance(widget, ttk.Button) and widget["text"] == label:
                return widget
            widgets.extend(widget.winfo_children())
        self.fail(f"button not found: {label}")

    def snapshot(self):
        app = self.app
        return (
            id(app.game), tuple(map(tuple, app.game.board)), tuple(app.moves),
            None if app.replay_moves is None else tuple(app.replay_moves), app.replay_index,
            app.game.winner, app.game.current_player, tuple(app.game.last_moves.items()),
            app._generation, app.pending, app.paused, app._thinking_started,
            app.status.get(), app.detail.get(), app.size.get(), app.win.get(),
            tuple(app.history.item(item, "values") for item in app.history.get_children()),
            str(app.pause_button["state"]), app.pause_button["text"],
            tuple(str(button["state"]) for button in app.replay_buttons.values()),
        )

    def click(self, row, col):
        x, y, step = self.app._metrics()
        self.app._on_click(SimpleNamespace(x=x + col * step, y=y + row * step))

    def assert_display(self, moves, n=5, winner=None):
        board = [[0] * n for _ in range(n)]
        last = {1: None, 2: None}
        for index, (row, col) in enumerate(moves):
            player = 1 + index % 2
            board[row][col] = player
            last[player] = (row, col)
        self.assertEqual(self.app.game.board, board)
        self.assertEqual(self.app.moves, moves)
        self.assertEqual(self.app.game.move_count, len(moves))
        self.assertEqual(self.app.game.last_moves, last)
        self.assertEqual(self.app.game.winner, winner)
        expected_player = 1 + (len(moves) - 1) % 2 if winner is not None else 1 + len(moves) % 2
        self.assertEqual(self.app.game.current_player, expected_player)
        self.assertEqual(len(self.app.canvas.find_withtag("stone")), len(moves))
        self.assertEqual(len(self.app.history.get_children()), len(moves))
        self.assertEqual(len(self.app.canvas.find_withtag("last")), int(bool(moves)))

    def test_save_button_empty_and_in_progress_game(self):
        for move in [None] + PARTIAL:
            with self.subTest(move=move):
                if move is not None:
                    self.click(*move)
                before = self.snapshot()
                with patch("gui.filedialog.asksaveasfilename", return_value=str(self.path())):
                    self.button("保存棋谱").invoke()
                self.assertEqual(load_record(self.path()), record_data(self.app.moves))
                self.assertEqual(self.snapshot()[:12], before[:12])
                self.assertIn("已保存", self.app.detail.get())

    def test_open_button_loads_rules_and_starts_from_empty_board(self):
        self.click(4, 4)
        save_record(self.path(), 9, 4, OVERLINE)
        with patch("gui.filedialog.askopenfilename", return_value=str(self.path())):
            self.button("打开棋谱").invoke()
        self.assertEqual((self.app.size.get(), self.app.win.get()), ("9", "4"))
        self.assertEqual(self.app.replay_moves, OVERLINE)
        self.assertEqual(self.app.replay_index, 0)
        self.assert_display([], 9)
        self.assertEqual(str(self.app.pause_button["state"]), "disabled")

    def test_every_prefix_forward_and_backward_matches_board_history_and_winner(self):
        self.app.show_numbers.set(True)
        for name, n, k, moves, winner in FINISHED:
            with self.subTest(name=name):
                save_record(self.path(), n, k, moves)
                self.app.load_replay(self.path())
                for index in list(range(len(moves) + 1)) + list(range(len(moves), -1, -1)):
                    self.app.step_replay(index - self.app.replay_index)
                    self.assert_display(moves[:index], n, winner if index == len(moves) else None)
                    self.assertEqual(len(self.app.canvas.find_withtag("number")), index)
                    self.assertEqual(len(self.app.canvas.find_withtag("win")),
                                     int(index == len(moves) and bool(winner)))
                    self.assertIn(f"第 {index} / {len(moves)} 手", self.app.status.get())

    def test_replay_clamps_boundaries_and_buttons_follow_position(self):
        save_record(self.path(), 5, 3, BLACK_WIN)
        self.app.load_replay(self.path())
        self.app.step_replay(-100)
        self.assert_display([])
        self.assertEqual(str(self.app.replay_buttons[-1]["state"]), "disabled")
        self.app.replay_buttons[1].invoke()
        self.assert_display(BLACK_WIN[:1])
        self.app.replay_buttons[1000000].invoke()
        self.assert_display(BLACK_WIN, winner=1)
        self.assertEqual(str(self.app.replay_buttons[1]["state"]), "disabled")
        self.assertEqual(str(self.app.replay_buttons[1000000]["state"]), "disabled")
        self.app.step_replay(100)
        self.assert_display(BLACK_WIN, winner=1)
        self.app.replay_buttons[-1].invoke()
        self.assert_display(BLACK_WIN[:-1])

    def test_replay_save_exports_the_displayed_prefix_not_future_moves(self):
        source = self.path("source.json")
        save_record(source, 5, 3, BLACK_WIN)
        original = source.read_bytes()
        self.app.load_replay(source)
        for index in (0, 3, 5):
            with self.subTest(index=index):
                self.app.step_replay(index - self.app.replay_index)
                with patch("gui.filedialog.asksaveasfilename", return_value=str(self.path())):
                    self.app.save()
                self.assertEqual(load_record(self.path()), record_data(BLACK_WIN[:index]))
                self.assertEqual(source.read_bytes(), original)
                self.assertEqual(self.app.replay_moves, BLACK_WIN)

    def test_replay_is_read_only_and_does_not_start_ai(self):
        save_record(self.path(), 5, 3, PARTIAL)
        self.app.load_replay(self.path())
        self.app.step_replay(2)
        before = self.snapshot()
        self.click(4, 4)
        self.app.toggle_pause()
        self.app._start_ai(self.app._generation)
        self.app._schedule_turn()
        self.assertEqual(self.snapshot(), before)

    def test_empty_record_has_disabled_replay_controls(self):
        save_record(self.path(), 5, 3, [])
        self.app.load_replay(self.path())
        self.app.step_replay(100)
        self.assert_display([])
        self.assertTrue(all(str(button["state"]) == "disabled"
                            for button in self.app.replay_buttons.values()))

    def test_invalid_import_preserves_current_game_or_replay(self):
        self.click(4, 4)
        for replay in (False, True):
            if replay:
                save_record(self.path(), 5, 3, PARTIAL)
                self.app.load_replay(self.path())
                self.app.step_replay(2)
            for content in (b"{", b"\xff", json.dumps(record_data([(0, 0), (0, 0)])).encode(),
                            json.dumps({**record_data(), "win_length": 6}).encode()):
                with self.subTest(replay=replay, content=content):
                    self.path("bad.json").write_bytes(content)
                    before = self.snapshot()
                    with patch("gui.filedialog.askopenfilename", return_value=str(self.path("bad.json"))), \
                            patch("gui.messagebox.showerror") as error:
                        self.app.open()
                    error.assert_called_once()
                    self.assertEqual(self.snapshot(), before)

    def test_missing_file_and_cancelled_open_preserve_game(self):
        self.click(4, 4)
        before = self.snapshot()
        with patch("gui.filedialog.askopenfilename", return_value=str(self.path("missing.json"))), \
                patch("gui.messagebox.showerror") as error:
            self.app.open()
        error.assert_called_once()
        self.assertEqual(self.snapshot(), before)
        with patch("gui.filedialog.askopenfilename", return_value=""):
            self.app.open()
        self.assertEqual(self.snapshot(), before)

    def test_cancelled_and_failed_save_preserve_game(self):
        self.click(4, 4)
        before = self.snapshot()
        with patch("gui.filedialog.asksaveasfilename", return_value=""):
            self.app.save()
        self.assertEqual(self.snapshot(), before)
        with patch("gui.filedialog.asksaveasfilename", return_value=str(self.path("missing") / "file.json")), \
                patch("gui.messagebox.showerror") as error:
            self.app.save()
        error.assert_called_once()
        self.assertEqual(self.snapshot(), before)

    def test_shortcut_handlers_save_open_and_jump_to_selected_history(self):
        for move in PARTIAL:
            self.click(*move)
        event = SimpleNamespace(widget=self.app.path_entries[1])
        with patch("gui.filedialog.asksaveasfilename", return_value=str(self.path())):
            self.assertEqual(self.app._shortcut(event, self.app.save, allow_edit=True), "break")
        with patch("gui.filedialog.askopenfilename", return_value=str(self.path())):
            self.assertEqual(self.app._shortcut(event, self.app.open, allow_edit=True), "break")
        self.app._replay_shortcut(SimpleNamespace(widget=self.app.canvas), 1)
        self.assert_display(PARTIAL[:1])
        self.app.step_replay(100)
        self.app.history.selection_set(self.app.history.get_children()[0])
        self.app._jump_to_history(None)
        self.assert_display(PARTIAL[:1])

    def test_loading_another_record_clears_previous_history(self):
        save_record(self.path(), 5, 3, BLACK_WIN)
        self.app.load_replay(self.path())
        self.app.step_replay(100)
        save_record(self.path(), 9, 4, OVERLINE)
        self.app.load_replay(self.path())
        self.assert_display([], 9)
        self.assertEqual(self.app.replay_index, 0)
        self.app.step_replay(3)
        self.assert_display(OVERLINE[:3], 9)

    def test_new_game_exits_replay_without_carrying_old_moves(self):
        save_record(self.path(), 5, 3, BLACK_WIN)
        self.app.load_replay(self.path())
        self.app.step_replay(100)
        self.app.new_game()
        self.assertIsNone(self.app.replay_moves)
        self.assert_display([])
        self.click(4, 4)
        self.assert_display([(4, 4)])

    def test_import_discards_result_from_a_real_in_flight_ai_worker(self):
        entered, release = threading.Event(), threading.Event()

        class GatedAI:
            def get_move(self, board, opponent_last_move, time_limit):
                entered.set()
                release.wait(2)
                return (4, 4)

        self.app.players[1] = (GatedAI(), "Gated AI")
        self.app.time_limit = 2
        self.app._start_ai(self.app._generation)
        self.addCleanup(release.set)
        self.assertTrue(entered.wait(1), "AI worker did not start")
        old_generation = self.app._generation
        save_record(self.path(), 5, 3, PARTIAL)
        self.app.load_replay(self.path())
        self.app.step_replay(2)
        before = self.snapshot()
        release.set()
        result = self.app._results.get(timeout=3)
        self.assertEqual(result[0], old_generation)
        self.assertIsNone(result[4])
        self.app._results.put(result)
        self.app._poll_results()
        self.assertEqual(self.snapshot(), before)

    def test_actual_v2_human_games_both_colors_save_and_replay(self):
        for human in ("黑棋先手", "白棋后手"):
            with self.subTest(human=human), patch.object(self.app, "_schedule_turn"), \
                    patch("gui.messagebox.showerror") as error:
                self.app.mode.set("人机对战")
                self.app.human.set(human)
                self.app.new_game()
                error.assert_not_called()
                ai_names = [name for ai, name in self.app.players.values() if ai is not None]
                self.assertEqual(ai_names, ["WindowSearchV2（gomoku_ai_v2.py）"])
                while not self.app.game.finished:
                    if self.app.players[self.app.game.current_player][0] is None:
                        move = next((r, c) for r, row in enumerate(self.app.game.board)
                                    for c, cell in enumerate(row) if not cell)
                        self.click(*move)
                    else:
                        self.app._start_ai(self.app._generation)
                        result = self.app._results.get(timeout=3)
                        self.assertIsNone(result[4])
                        self.app._results.put(result)
                        self.app._poll_results()
                    self.assertLessEqual(self.app.game.move_count, 25)
                moves, winner = self.app.moves[:], self.app.game.winner
                with patch("gui.filedialog.asksaveasfilename", return_value=str(self.path())):
                    self.app.save()
                self.assertEqual(load_record(self.path()), record_data(moves))
                self.app.load_replay(self.path())
                self.app.step_replay(100)
                self.assert_display(moves, winner=winner)
                error.assert_not_called()

    def test_forfeit_record_contains_legal_moves_not_forfeit_metadata(self):
        self.click(0, 0)
        self.app._results.put((self.app._generation, 2, (True, 0), 0.001, None))
        self.app._poll_results()
        self.assertEqual(self.app.game.winner, 1)
        self.assertIn("协议判负", self.app.status.get())
        with patch("gui.filedialog.asksaveasfilename", return_value=str(self.path())):
            self.app.save()
        self.assertEqual(load_record(self.path()), record_data([(0, 0)]))
        self.app.load_replay(self.path())
        self.app.step_replay(100)
        self.assert_display([(0, 0)])


if __name__ == "__main__":
    unittest.main(verbosity=2)
