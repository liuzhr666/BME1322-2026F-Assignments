# BME1322 作业仓库

上海科技大学 BME1322「人工智能」课程的个人作业仓库。每次作业一个子目录，最终提交在对应 commit 上打 tag。

| 作业 | 主题 | 目录 | 提交 tag |
| --- | --- | --- | --- |
| Assignment 0 | 用 AI 学 AI——个人「与 AI 协作」工作流 | [`assignment-0/`](assignment-0/) | `assignment-zero` |
| Assignment 1 | 广义五子棋、对抗搜索与 Alpha-Beta 剪枝 | [`assignment1/`](assignment1/) | `assignment-one` |

## Assignment 1：广义五子棋

支持可配置 N×N 棋盘、K 连珠，以及人人、人机、机机三种模式，提供 CLI 与 Tkinter GUI。正式评赛入口为 `assignment1/gomoku_ai.py` 中的 `GomokuAI`，使用 Minimax / Alpha-Beta；MCTS 与 PVS 为可选对照，不替换默认入口。

- [运行说明](assignment1/README.md)：参数、三种模式、外部 AI、棋谱保存与回放。
- [报告正文](assignment1/report.md)：设计、算法出处、核心实验、默认配置决策及后续研究计划。
- [实验附录](assignment1/report_appendix.md)：详细对照、图表、统计口径和原始证据。
- 已保存的自动化验证：干净目录 **89 项测试通过、11 项实际调用验收通过、744 局数据审计通过**。见[测试日志](assignment1/results/unit_tests_clean.txt)、[验收记录](assignment1/results/submission_acceptance.json)和[数据审计](assignment1/results/verification_clean.json)。

需要 Python ≥3.10，游戏与 AI 仅使用标准库；GUI 需要带 Tk 的 Python。在仓库根目录运行：

```powershell
python assignment1/main.py --gui
python assignment1/main.py --mode ava --ai-white random --board 9 --win 4 --time 0.1
```

## AI 辅助与人工核验

课程允许 AI 辅助，要求**诚实披露并进行人工核验**。报告说明工具参与范围与资料、算法出处，实验数字来自实际记录，并保留复现方法。

人工核验重点：对照讲义检查实现，阅读搜索与评估逻辑，核对报告数字与原始结果，实际检查 CLI/GUI 和棋谱功能。自动化验收与人工审阅分别记录，不将自动化测试通过写成人工核验完成。

协作者：`heiyue49`、`qianwangsh`。
