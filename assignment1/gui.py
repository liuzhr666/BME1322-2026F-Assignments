"""Tkinter desktop game. AI workers never access Tk widgets directly."""

import queue
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from ai_profiles import PROFILES
from arena import call_get_move, load_ai
from gomoku_game import DIRECTIONS, GomokuGame
from records import load_record, save_record

MODES = {"人机对战": "hva", "人人对战": "hvh", "机机对战": "ava"}


class GomokuApp:
    def __init__(self, root, args):
        self.root = root
        self.root.title("连珠 · 广义五子棋")
        self.root.geometry("1100x790")
        self.root.minsize(960, 760)
        self.root.configure(bg="#f5f3ee")
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self._closed = False
        self._generation = 0
        self._results = queue.Queue()
        self.pending = False
        self.paused = False
        self._thinking_started = None
        self._activity_running = False
        self._hover_cell = None
        self._forfeit_reason = None
        self.replay_moves = None
        self.replay_index = 0
        self.moves = []
        self.players = {}
        self.mode = tk.StringVar(value=next(label for label, code in MODES.items() if code == args.mode))
        self.human = tk.StringVar(value="黑棋先手" if args.human == "black" else "白棋后手")
        self.size = tk.StringVar(value=str(args.board))
        self.win = tk.StringVar(value=str(args.win))
        self.budget = tk.StringVar(value=str(args.time))
        self.profile = {}
        self.paths = {}
        self.path_rows = {}
        self.ai_combos = {}
        self.path_entries = {}
        self.browse_buttons = {}
        for player, path in ((1, args.ai_black), (2, args.ai_white)):
            path = Path(path).resolve()
            label = next((name for name, value in PROFILES.items() if value == path), "外部 AI 文件")
            self.profile[player] = tk.StringVar(value=label)
            self.paths[player] = tk.StringVar(value=str(path))
        self.status = tk.StringVar()
        self.detail = tk.StringVar(value="点击棋盘交叉点落子 · 坐标从 0 开始")
        self.thinking = tk.StringVar()
        self.show_numbers = tk.BooleanVar(value=False)
        self._build()
        self.mode.trace_add("write", lambda *_: self._update_setup_controls())
        self.human.trace_add("write", lambda *_: self._update_setup_controls())
        for player in (1, 2):
            self.profile[player].trace_add("write", lambda *_, p=player: self._profile_changed(p))
        for key, action in (("<Control-s>", self.save), ("<Control-o>", self.open)):
            self.root.bind(key, lambda event, fn=action: self._shortcut(event, fn, allow_edit=True))
        self._bind_pause_shortcut(self.root)
        for key, delta in (("<Left>", -1), ("<Right>", 1)):
            self.root.bind(key, lambda event, d=delta: self._replay_shortcut(event, d))
        self.game = GomokuGame(args.board, args.win)
        self.new_game()
        self.root.after(25, self._poll_results)
        self.root.update_idletasks()

    def _build(self):
        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure("TFrame", background="#f5f3ee")
        style.configure("TLabel", background="#f5f3ee", foreground="#26392f", font=("Microsoft YaHei UI", 10))
        style.configure("TButton", font=("Microsoft YaHei UI", 10), padding=6)
        style.configure("Accent.TButton", background="#2b6751", foreground="white", padding=9)
        style.map("Accent.TButton", background=[("active", "#3d8067")])
        style.configure("Treeview", font=("Microsoft YaHei UI", 9), rowheight=25)
        header = tk.Frame(self.root, bg="#223b31", padx=24, pady=13)
        header.pack(fill="x")
        tk.Label(header, text="连珠", bg="#223b31", fg="#fff7e9",
                 font=("Microsoft YaHei UI", 23, "bold")).pack(side="left")
        tk.Label(header, text="GOMOKU  /  自定义棋盘与连珠数", bg="#223b31", fg="#c9d9cb",
                 font=("Microsoft YaHei UI", 10)).pack(side="left", padx=20)
        body = ttk.Frame(self.root, padding=14)
        body.pack(fill="both", expand=True)
        body.columnconfigure(0, weight=1)
        body.rowconfigure(0, weight=1)
        board_panel = ttk.Frame(body)
        board_panel.grid(row=0, column=0, sticky="nsew", padx=(0, 18))
        board_panel.columnconfigure(0, weight=1)
        board_panel.rowconfigure(0, weight=1)
        self.canvas = tk.Canvas(board_panel, width=690, height=650, bg="#ead3a8", highlightthickness=0)
        self.canvas.grid(row=0, column=0, sticky="nsew")
        self.canvas.bind("<Button-1>", self._on_click)
        self.canvas.bind("<Motion>", self._on_motion)
        self.canvas.bind("<Leave>", lambda event: self._clear_preview())
        self.canvas.bind("<Configure>", self._resize_board)
        activity = ttk.Frame(board_panel)
        activity.grid(row=1, column=0, sticky="ew", pady=(8, 0))
        self.progress = ttk.Progressbar(activity, mode="indeterminate", length=140)
        self.progress.pack(side="left")
        ttk.Label(activity, textvariable=self.thinking).pack(side="left", padx=10)
        self.status_label = ttk.Label(board_panel, textvariable=self.status,
                                      font=("Microsoft YaHei UI", 12, "bold"), wraplength=650)
        self.status_label.grid(row=2, column=0, sticky="w", pady=(12, 2))
        self.detail_label = ttk.Label(board_panel, textvariable=self.detail, wraplength=650)
        self.detail_label.grid(row=3, column=0, sticky="w")
        side = ttk.Frame(body, width=290)
        side.grid(row=0, column=1, sticky="ns")
        side.columnconfigure(1, weight=1)
        ttk.Label(side, text="开始一局", font=("Microsoft YaHei UI", 16, "bold")).grid(
            row=0, column=0, columnspan=2, sticky="w", pady=(0, 12))
        fields = (("对战模式", self.mode, list(MODES)), ("人类棋色", self.human, ["黑棋先手", "白棋后手"]))
        for row, (label, variable, values) in enumerate(fields, 1):
            ttk.Label(side, text=label).grid(row=row, column=0, sticky="w", pady=4)
            combo = ttk.Combobox(side, textvariable=variable, values=values, state="readonly", width=21)
            combo.grid(row=row, column=1, sticky="ew", pady=4)
            if row == 2:
                self.human_combo = combo
        for row, label, variable in ((3, "棋盘大小 N", self.size), (4, "连珠数量 K", self.win),
                                     (5, "每步秒数", self.budget)):
            ttk.Label(side, text=label).grid(row=row, column=0, sticky="w", pady=4)
            ttk.Entry(side, textvariable=variable, width=23).grid(row=row, column=1, sticky="ew", pady=4)
        for player, row in ((1, 6), (2, 9)):
            ttk.Label(side, text="黑棋 AI" if player == 1 else "白棋 AI").grid(
                row=row, column=0, sticky="w", pady=(9, 4))
            combo = ttk.Combobox(side, textvariable=self.profile[player], values=list(PROFILES),
                                 state="readonly", width=21)
            combo.grid(row=row, column=1, sticky="ew", pady=(9, 4))
            self.ai_combos[player] = combo
            path_row = ttk.Frame(side)
            path_row.grid(row=row + 1, column=0, columnspan=2, sticky="ew")
            entry = ttk.Entry(path_row, textvariable=self.paths[player], width=22)
            entry.pack(side="left", fill="x", expand=True)
            self.path_entries[player] = entry
            button = ttk.Button(path_row, text="选择…", command=lambda p=player: self._browse_ai(p))
            button.pack(side="right")
            self.browse_buttons[player] = button
            self.path_rows[player] = path_row
            self._profile_changed(player)
        ttk.Label(side, text="设置应用于下一局 · 空格暂停 / 继续", foreground="#63756a").grid(
            row=11, column=0, columnspan=2, sticky="w", pady=(6, 0))
        ttk.Button(side, text="开始 / 重新开局", style="Accent.TButton", command=self.new_game).grid(
            row=12, column=0, columnspan=2, sticky="ew", pady=(12, 5))
        self.pause_button = ttk.Button(side, text="暂停", command=self.toggle_pause)
        self.pause_button.grid(row=13, column=0, columnspan=2, sticky="ew")
        toolbar = ttk.Frame(side)
        toolbar.grid(row=14, column=0, columnspan=2, sticky="ew", pady=(10, 5))
        for label, command in (("保存棋谱", self.save), ("打开棋谱", self.open)):
            ttk.Button(toolbar, text=label, command=command).pack(side="left", expand=True, fill="x")
        history_panel = ttk.Frame(side)
        history_panel.grid(row=15, column=0, columnspan=2, sticky="nsew", pady=5)
        history_panel.columnconfigure(0, weight=1)
        history_panel.rowconfigure(0, weight=1)
        self.history = ttk.Treeview(history_panel, columns=("ply", "player", "move", "time"),
                                    show="headings", height=4, selectmode="browse")
        for key, label, width in (("ply", "手", 30), ("player", "棋色", 43),
                                  ("move", "行,列", 75), ("time", "秒", 65)):
            self.history.heading(key, text=label)
            self.history.column(key, width=width, anchor="center", stretch=True)
        self.history.grid(row=0, column=0, sticky="nsew")
        scrollbar = ttk.Scrollbar(history_panel, orient="vertical", command=self.history.yview)
        scrollbar.grid(row=0, column=1, sticky="ns")
        self.history.configure(yscrollcommand=scrollbar.set)
        self.history.bind("<Double-1>", self._jump_to_history)
        side.rowconfigure(15, weight=1)
        replay = ttk.Frame(side)
        replay.grid(row=16, column=0, columnspan=2, sticky="ew")
        self.replay_buttons = {}
        for label, delta in (("◀ 上一步", -1), ("下一步 ▶", 1), ("到末尾", 1000000)):
            button = ttk.Button(replay, text=label, command=lambda d=delta: self.step_replay(d))
            button.pack(side="left", expand=True, fill="x")
            self.replay_buttons[delta] = button
        ttk.Checkbutton(side, text="显示手数", variable=self.show_numbers, command=self._draw_board).grid(
            row=17, column=0, sticky="w", pady=(5, 0))
        ttk.Label(side, text="Ctrl+S / Ctrl+O", foreground="#63756a").grid(
            row=17, column=1, sticky="e", pady=(5, 0))

    def _update_setup_controls(self):
        mode = MODES[self.mode.get()]
        human = 1 if self.human.get() == "黑棋先手" else 2
        self.human_combo.configure(state="readonly" if mode == "hva" else "disabled")
        for player, combo in self.ai_combos.items():
            active = mode == "ava" or (mode == "hva" and player != human)
            combo.configure(state="readonly" if active else "disabled")
            self.path_entries[player].configure(state="normal" if active else "disabled")
            self.browse_buttons[player].configure(state="normal" if active else "disabled")
            if active and self.profile[player].get() == "外部 AI 文件":
                self.path_rows[player].grid()
            else:
                self.path_rows[player].grid_remove()

    def _shortcut(self, event, action, *, allow_edit=False):
        if not allow_edit and isinstance(event.widget, (tk.Entry, ttk.Entry, ttk.Combobox, ttk.Spinbox)):
            return None
        action()
        return "break"

    def _bind_pause_shortcut(self, widget):
        # Widget bindings run before the class binding that would click a button.
        widget.bind("<space>", lambda event: self._shortcut(event, self.toggle_pause))
        for child in widget.winfo_children():
            self._bind_pause_shortcut(child)

    def _replay_shortcut(self, event, delta):
        if self.replay_moves is None:
            return None
        return self._shortcut(event, lambda: self.step_replay(delta))

    def _jump_to_history(self, event):
        if self.replay_moves is not None and self.history.selection():
            item = self.history.selection()[0]
            ply = int(self.history.item(item, "values")[0])
            self.step_replay(ply - self.replay_index)

    def _browse_ai(self, player):
        path = filedialog.askopenfilename(parent=self.root, title="选择符合统一协议的 AI", filetypes=[("Python", "*.py")])
        if path:
            self.profile[player].set("外部 AI 文件")
            self.paths[player].set(path)
            self._profile_changed(player)

    def _profile_changed(self, player):
        path = PROFILES[self.profile[player].get()]
        if path:
            self.paths[player].set(str(path))
        self._update_setup_controls()

    def _invalidate(self):
        self._generation += 1
        self.pending = False
        self._thinking_started = None
        self._update_activity()

    def new_game(self):
        import math

        try:
            n, k, budget = int(self.size.get()), int(self.win.get()), float(self.budget.get())
            game = GomokuGame(n, k)
            if not math.isfinite(budget) or budget <= 0:
                raise ValueError("每步秒数必须为正数")
            mode = MODES[self.mode.get()]
            human = 1 if self.human.get() == "黑棋先手" else 2
            players = {}
            for player in (1, 2):
                if mode == "hvh" or (mode == "hva" and human == player):
                    players[player] = (None, "人类")
                else:
                    path = PROFILES[self.profile[player].get()] or Path(self.paths[player].get())
                    path = path.expanduser().resolve()
                    cls, name = load_ai(path)
                    display_name = next((label for label, builtin in PROFILES.items()
                                         if builtin == path), None)
                    if display_name is None:
                        display_name = (f"外部 AI（{path.name}）" if name == path.parent.name else
                                        f"{name}（{path.name}）")
                    players[player] = (cls(player, n, k), display_name)
        except Exception as exc:
            messagebox.showerror("无法开始", str(exc), parent=self.root)
            return
        self._invalidate()
        self.game, self.players, self.time_limit = game, players, budget
        self.moves = []
        self.paused = False
        self._forfeit_reason = None
        self.replay_moves = None
        self.history.delete(*self.history.get_children())
        self.pause_button.configure(text="暂停")
        self.detail.set(f"{n} × {n} 棋盘 · {k} 子及以上获胜 · 每步 {budget:g} 秒")
        self._refresh()
        self._schedule_turn()

    def _metrics(self):
        width, height = self.canvas.winfo_width(), self.canvas.winfo_height()
        if width < 80 or height < 80:
            width, height = 690, 650
        span = max(1, min(width, height) - 80)
        return (width - span) / 2, (height - span) / 2, span / (self.game.board_size - 1)

    def _resize_board(self, event):
        if hasattr(self, "status_label"):
            for label in (self.status_label, self.detail_label):
                label.configure(wraplength=max(120, event.width - 8))
        self._draw_board()

    def _draw_board(self):
        if not hasattr(self, "game"):
            return
        canvas = self.canvas
        self._clear_preview()
        canvas.delete("all")
        x, y, step = self._metrics()
        n = self.game.board_size
        end_x, end_y = x + (n - 1) * step, y + (n - 1) * step
        for i in range(n):
            canvas.create_line(x, y + i * step, end_x, y + i * step, fill="#94764c")
            canvas.create_line(x + i * step, y, x + i * step, end_y, fill="#94764c")
            canvas.create_text(x + i * step, y - 22, text=str(i), fill="#6a5133", font=("Segoe UI", 9))
            canvas.create_text(x - 23, y + i * step, text=str(i), fill="#6a5133", font=("Segoe UI", 9))
        for r, c in {(n // 2, n // 2)}:
            px, py = x + c * step, y + r * step
            canvas.create_oval(px - 3, py - 3, px + 3, py + 3, fill="#85653e", outline="")
        radius = step * 0.41
        numbers = {move: ply for ply, move in enumerate(self.moves, 1)} if self.show_numbers.get() else {}
        for row in range(n):
            for col in range(n):
                player = self.game.board[row][col]
                if not player:
                    continue
                px, py = x + col * step, y + row * step
                canvas.create_oval(px - radius + 2, py - radius + 3, px + radius + 2, py + radius + 3,
                                   fill="#ae9269", outline="")
                canvas.create_oval(px - radius, py - radius, px + radius, py + radius,
                                   fill="#242725" if player == 1 else "#fffdf5",
                                   outline="#121c16" if player == 1 else "#bcbaa9", width=1.3, tags="stone")
                if (row, col) in numbers:
                    canvas.create_text(px, py, text=str(numbers[row, col]),
                                       fill="#fffdf5" if player == 1 else "#242725",
                                       font=("Segoe UI", max(8, min(18, int(step * 0.3))), "bold"), tags="number")
        if self.moves:
            row, col = self.moves[-1]
            px, py = x + col * step, y + row * step
            canvas.create_oval(px - 3, py - 3, px + 3, py + 3, fill="#dc7355", outline="", tags="last")
        run = self._winning_run()
        if run:
            (r1, c1), (r2, c2) = run
            canvas.create_line(x + c1 * step, y + r1 * step, x + c2 * step, y + r2 * step,
                               fill="#be553a", width=4, capstyle="round", tags="win")

    def _winning_run(self):
        if not self.game.winner or not self.moves:
            return None
        row, col = self.moves[-1]
        player, n = self.game.winner, self.game.board_size
        if self.game.board[row][col] != player:
            return None
        for dr, dc in DIRECTIONS:
            ends, count = [], 1
            for sign in (-1, 1):
                r, c = row, col
                while (0 <= r + sign * dr < n and 0 <= c + sign * dc < n and
                       self.game.board[r + sign * dr][c + sign * dc] == player):
                    r, c = r + sign * dr, c + sign * dc
                    count += 1
                ends.append((r, c))
            if count >= self.game.win_length:
                return ends
        return None

    def _refresh(self):
        self._draw_board()
        self._update_activity()
        self.pause_button.configure(state="disabled" if self.replay_moves is not None or self.game.finished else "normal")
        for delta, button in self.replay_buttons.items():
            enabled = self.replay_moves is not None and (
                self.replay_index > 0 if delta < 0 else self.replay_index < len(self.replay_moves)
            )
            button.configure(state="normal" if enabled else "disabled")
        if self.replay_moves is not None:
            self.status.set(f"棋谱回放 · 第 {self.replay_index} / {len(self.replay_moves)} 手")
        elif self.game.finished:
            if not self.game.winner:
                self.status.set("和棋 · 棋盘已满")
            else:
                color = "黑棋" if self.game.winner == 1 else "白棋"
                name = self.players[self.game.winner][1]
                result = "对方协议判负" if self._forfeit_reason else f"共 {len(self.moves)} 手"
                self.status.set(f"{color} · {name} 获胜 · {result}")
        else:
            player = self.game.current_player
            ai, name = self.players[player]
            if self.paused:
                state = "已暂停 · 正在计算的一步完成后停止续下" if self.pending else "已暂停"
            else:
                state = "思考中…" if self.pending else "等待落子" if ai is None else "准备思考…"
            self.status.set(f"{'黑棋' if player == 1 else '白棋'} · {name} · {state}")

    def _update_activity(self):
        if self.pending:
            if not self._activity_running:
                self.progress.start(15)
                self._activity_running = True
            elapsed = time.perf_counter() - self._thinking_started
            self.thinking.set(f"AI 思考 {elapsed:.1f} 秒 · 预算 {self.time_limit:g} 秒")
        else:
            if self._activity_running:
                self.progress.stop()
                self._activity_running = False
            self.thinking.set("")

    def _clear_preview(self):
        self.canvas.delete("preview")
        self.canvas.configure(cursor="")
        self._hover_cell = None

    def _on_motion(self, event):
        if (self.pending or self.paused or self.replay_moves is not None or self.game.finished or
                self.players[self.game.current_player][0] is not None):
            self._clear_preview()
            return
        x, y, step = self._metrics()
        row, col = round((event.y - y) / step), round((event.x - x) / step)
        if abs(event.x - x - col * step) > step * 0.46 or abs(event.y - y - row * step) > step * 0.46:
            self._clear_preview()
            return
        try:
            self.game.validate_move((row, col))
        except ValueError:
            self._clear_preview()
            return
        if self._hover_cell == (row, col):
            return
        self._clear_preview()
        self._hover_cell = (row, col)
        self.canvas.configure(cursor="hand2")
        px, py, radius = x + col * step, y + row * step, step * 0.4
        self.canvas.create_oval(px - radius, py - radius, px + radius, py + radius,
                                outline="#26392f" if self.game.current_player == 1 else "#fffdf5",
                                width=2, dash=(4, 3), tags="preview")

    def _on_click(self, event):
        self.canvas.focus_set()
        if self.pending or self.paused or self.replay_moves is not None or self.game.finished:
            return
        if self.players[self.game.current_player][0] is not None:
            return
        x, y, step = self._metrics()
        row, col = round((event.y - y) / step), round((event.x - x) / step)
        if abs(event.x - x - col * step) > step * 0.46 or abs(event.y - y - row * step) > step * 0.46:
            return
        try:
            self.game.validate_move((row, col))
        except ValueError:
            self.detail.set("请选择棋盘内的空交叉点")
            return
        self._place((row, col), None)

    def _place(self, move, elapsed):
        player = self.game.current_player
        self.game.play(move)
        self.moves.append(move)
        self._append_history(move, player, elapsed)
        self.detail.set(f"最近一步：({move[0]}, {move[1]}) · " +
                        ("人类落子" if elapsed is None else f"用时 {elapsed:.3f} 秒"))
        self._refresh()
        self._schedule_turn()

    def _append_history(self, move, player, elapsed):
        item = self.history.insert("", "end", values=(len(self.moves), "黑" if player == 1 else "白",
                                                      f"{move[0]},{move[1]}", "—" if elapsed is None else f"{elapsed:.3f}"))
        self.history.see(item)

    def _schedule_turn(self):
        if self.game.finished or self.paused or self.pending or self.replay_moves is not None or self._closed:
            return
        if self.players[self.game.current_player][0] is not None:
            generation = self._generation
            self.root.after(100, lambda: self._start_ai(generation))

    def _start_ai(self, generation):
        if generation != self._generation or self.pending or self.paused or self.game.finished or self._closed:
            return
        player = self.game.current_player
        ai = self.players[player][0]
        if ai is None or self.replay_moves is not None:
            return
        board = [row[:] for row in self.game.board]
        last, budget = self.game.last_moves[3 - player], self.time_limit
        self.pending = True
        self._thinking_started = time.perf_counter()
        self._refresh()

        def worker():
            move, elapsed, error = call_get_move(ai, board, last, budget)
            self._results.put((generation, player, move, elapsed, error))

        threading.Thread(target=worker, daemon=True).start()

    def _poll_results(self):
        if self._closed:
            return
        while True:
            try:
                generation, player, move, elapsed, error = self._results.get_nowait()
            except queue.Empty:
                break
            if generation != self._generation:
                continue
            self.pending = False
            self._thinking_started = None
            try:
                # The judge watchdog owns the deadline; elapsed may include post-return scheduling.
                if error:
                    raise ValueError(error)
                self.game.validate_move(move)
            except ValueError as exc:
                self.game.winner = 3 - player
                self._forfeit_reason = str(exc)
                self._refresh()
                self.detail.set(f"对方判负：{exc}")
            else:
                self._place(move, elapsed)
        self._update_activity()
        self.root.after(25, self._poll_results)

    def toggle_pause(self):
        if self.replay_moves is not None or self.game.finished:
            return
        self.paused = not self.paused
        self.pause_button.configure(text="继续" if self.paused else "暂停")
        self._refresh()
        if not self.paused:
            self._schedule_turn()

    def save(self):
        path = filedialog.asksaveasfilename(parent=self.root, title="保存当前棋谱", defaultextension=".json",
                                          filetypes=[("Gomoku 棋谱", "*.json")])
        if path:
            try:
                save_record(path, self.game.board_size, self.game.win_length, self.moves)
                self.detail.set(f"已保存：{Path(path).name}")
            except (ValueError, OSError) as exc:
                messagebox.showerror("保存失败", str(exc), parent=self.root)

    def open(self):
        path = filedialog.askopenfilename(parent=self.root, title="打开棋谱", filetypes=[("Gomoku 棋谱", "*.json")])
        if path:
            try:
                self.load_replay(path)
            except (ValueError, OSError, TypeError) as exc:
                messagebox.showerror("无法读取棋谱", str(exc), parent=self.root)

    def load_replay(self, path):
        data = load_record(path)
        self._invalidate()
        self.paused = False
        self._forfeit_reason = None
        self.pause_button.configure(text="暂停")
        self.size.set(str(data["board_size"]))
        self.win.set(str(data["win_length"]))
        self.game = GomokuGame(data["board_size"], data["win_length"])
        self.replay_moves = [tuple(move) for move in data["moves"]]
        self.replay_index = 0
        self.moves = []
        self.history.delete(*self.history.get_children())
        self.detail.set(f"回放：{Path(path).name} · 开始新局可退出回放")
        self._refresh()

    def step_replay(self, delta):
        if self.replay_moves is None:
            return
        self.replay_index = max(0, min(len(self.replay_moves), self.replay_index + delta))
        self.game = GomokuGame(self.game.board_size, self.game.win_length)
        self.moves = []
        self.history.delete(*self.history.get_children())
        for move in self.replay_moves[:self.replay_index]:
            player = self.game.current_player
            self.game.play(move)
            self.moves.append(move)
            self._append_history(move, player, None)
        self._refresh()

    def close(self):
        self._closed = True
        self._invalidate()
        for callback in self.root.tk.call("after", "info"):
            self.root.after_cancel(callback)
        self.root.destroy()


def launch(args):
    root = tk.Tk()
    GomokuApp(root, args)
    root.mainloop()
    return 0


if __name__ == "__main__":
    import sys
    from main import main

    raise SystemExit(main(["--gui", *sys.argv[1:]]))
