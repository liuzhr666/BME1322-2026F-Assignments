"""Command-line game: human/human, human/AI, and protocol-compatible AI/AI."""

import argparse
import math
from pathlib import Path

from ai_profiles import BUILTIN_AI, resolve_ai
from arena import call_get_move, load_ai
from gomoku_game import GomokuGame
from records import save_record

ROOT = Path(__file__).resolve().parent
MODE_LABELS = {"hvh": "人人对战", "hva": "人机对战", "ava": "机机对战"}
MOVE_HELP = "输入行 列（坐标从 0 开始）；help 查看帮助，board 重画棋盘，save [文件] 保存棋谱，q 退出。"


def human_move(game, moves=()):
    while True:
        text = input(f"落子 [0–{game.board_size - 1}] / help / q > ").strip()
        command, _, argument = text.partition(" ")
        command = command.lower()
        if command in ("q", "quit", "exit"):
            return None
        if command in ("help", "h", "?"):
            print(MOVE_HELP)
            print(f"当前棋盘 {game.board_size}×{game.board_size}，{game.win_length} 子及以上获胜；示例：0 0 或 0,0。")
            continue
        if command in ("board", "b"):
            print(game.render())
            continue
        if command in ("save", "s"):
            path = argument.strip() or "gomoku_record.json"
            if len(path) >= 2 and path[0] == path[-1] and path[0] in ("'", '"'):
                path = path[1:-1]
            try:
                destination = Path(path).expanduser()
                save_record(destination, game.board_size, game.win_length, moves)
                print(f"已保存棋谱：{destination.resolve()}")
            except (ValueError, OSError) as exc:
                print(f"保存失败：{exc}")
            continue
        try:
            parts = text.replace(",", " ").split()
            if len(parts) != 2:
                raise ValueError("请输入两个整数，例如 0 0；其他操作输入 help")
            move = (int(parts[0]), int(parts[1]))
            game.validate_move(move)
            return move
        except ValueError as exc:
            print(f"Invalid move（无效落子）: {exc}")


def play(args):
    game = GomokuGame(args.board, args.win)
    players = {}
    for player in (1, 2):
        is_human = args.mode == "hvh" or (
            args.mode == "hva" and player == (1 if args.human == "black" else 2)
        )
        if is_human:
            players[player] = (None, "Human")
        else:
            path = args.ai_black if player == 1 else args.ai_white
            cls, name = load_ai(path)
            players[player] = (cls(player, args.board, args.win), name)
    moves = []
    print(f"Gomoku {args.board}x{args.board}, connect {args.win}, mode {args.mode}（{MODE_LABELS[args.mode]}）")
    print(f"黑棋 X 先行 · 白棋 O 后行 · 每步时限 {args.time:g} 秒")
    if args.mode != "ava":
        print(MOVE_HELP)
    if not args.quiet or args.mode != "ava":
        print(game.render())
    try:
        while not game.finished:
            player = game.current_player
            ai, name = players[player]
            label = f"{'Black X' if player == 1 else 'White O'} ({name})"
            if ai is None:
                print(f"{label} to move.")
                move = human_move(game, moves)
                if move is None:
                    print("Game cancelled（对局已取消）.")
                    return 0
            else:
                move, elapsed, error = call_get_move(
                    ai, game.board, game.last_moves[3 - player], args.time
                )
                # The judge owns the deadline; elapsed may include a scheduling tail.
                if error:
                    print(f"{label} forfeits: {error}")
                    print(f"Winner: {'White O' if player == 1 else 'Black X'}")
                    return 1
                try:
                    game.validate_move(move)
                except ValueError as exc:
                    print(f"{label} forfeits: illegal move ({exc})")
                    print(f"Winner: {'White O' if player == 1 else 'Black X'}")
                    return 1
                if not args.quiet:
                    print(f"{label} -> {move}, {elapsed:.4f}s")
            game.play(move)
            moves.append(move)
            if not args.quiet or args.mode != "ava":
                print(game.render())
        if game.winner == 0:
            print(f"Draw after {game.move_count} moves.")
        else:
            color = "Black X" if game.winner == 1 else "White O"
            print(f"Winner: {color} ({players[game.winner][1]}) after {game.move_count} moves.")
        return 0
    finally:
        if args.save_record:
            destination = args.save_record.expanduser()
            save_record(destination, game.board_size, game.win_length, moves)
            print(f"已保存棋谱：{destination.resolve()}")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="广义五子棋：人人、人机、机机对战；支持 CLI 与图形界面。",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        epilog="内置 AI 短名：" + "、".join(BUILTIN_AI) + "；也可以指定任意协议兼容的 .py 文件。",
    )
    parser.add_argument("--mode", choices=("hvh", "hva", "ava"), default="hva",
                        help="hvh=人人，hva=人机，ava=机机")
    parser.add_argument("--board", type=int, default=15, help="棋盘边长 N")
    parser.add_argument("--win", type=int, default=5, help="获胜连珠数 K，要求 3 <= K <= N")
    parser.add_argument("--time", type=float, default=5.0, help="每步 AI 时限（秒）")
    parser.add_argument("--human", choices=("black", "white"), default="black", help="人机模式中人类的棋色")
    parser.add_argument("--ai-black", type=resolve_ai, default=ROOT / "gomoku_ai.py", metavar="AI",
                        help="黑棋 AI 短名或文件路径")
    parser.add_argument("--ai-white", type=resolve_ai, default=ROOT / "gomoku_ai.py", metavar="AI",
                        help="白棋 AI 短名或文件路径")
    parser.add_argument("--save-record", type=Path, metavar="JSON", help="CLI 结束时保存合法落子棋谱，可在 GUI 回放")
    parser.add_argument("--quiet", action="store_true", help="机机模式隐藏逐手棋盘和落子输出")
    parser.add_argument("--gui", action="store_true", help="打开图形界面")
    args = parser.parse_args(argv)
    if args.gui and args.save_record:
        parser.error("--save-record 用于 CLI；GUI 请使用“保存棋谱”或 Ctrl+S")
    if not 3 <= args.win <= args.board:
        parser.error("require 3 <= --win <= --board")
    if not math.isfinite(args.time) or args.time <= 0:
        parser.error("--time must be positive and finite")
    try:
        if args.gui:
            from gui import launch
            return launch(args)
        return play(args)
    except (EOFError, KeyboardInterrupt):
        print("\nGame cancelled.")
        return 0
    except Exception as exc:
        print(f"Cannot run the game: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
