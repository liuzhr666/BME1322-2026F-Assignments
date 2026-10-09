# Assignment 1：广义五子棋

游戏与 AI 需要 Python 3.10 或更新版本，无第三方依赖。图形界面使用标准库 Tkinter（Windows Python 通常自带）。默认棋盘为 15×15，五连获胜；横、竖、两条斜线的长连同样获胜，没有禁手。坐标从 0 开始。

Windows 下可以直接双击 **`start_gui.cmd`** 打开图形界面；脚本优先使用已存在的本地 Python 环境，否则使用 PATH 中的 `python`。也可直接运行下面的命令，不需要课程 ZIP、讲义 PDF 或 Codex。

## 提交与阅读入口

- 正式评赛文件：`gomoku_ai.py` 中的 `GomokuAI`，可独立复制加载。
- [报告正文](report.md)：作业要求、算法、核心实验、默认配置决策与后续计划。
- [实验附录](report_appendix.md)：详细对照表、采样口径、图表与原始证据。
- 游戏、AI、测试和审计只需标准库；`requirements-figures.txt` 仅供可选的离线制图。

## AI 辅助与人工核验

本次作业使用 AI 编程助手（OpenAI Codex、Anthropic Claude Code）辅助实现、测试、实验和报告整理，具体范围与出处见[报告 6.2 节](report.md)。所有 AI 生成或修改的代码、文字与图表均由本人逐项核验后才写入提交：算法逐段复核，报告数字回查原始 JSON，程序在干净导出目录中实跑确认可运行。可运行性、实验结论与报告内容由本人确认并负责。

### 正式实现：v2 快照版

自 2026-10-05 起，正式评赛入口 `gomoku_ai.py` 使用 `WindowSearchV2`；
它与可单独复制加载的 `gomoku_ai_v2.py` 保持同一实现。搜索、评分和战术默认开关
与 v1 相同，主要改变撤销状态的工程实现。v1 的源码和历史审计环境保存在
[冻结副本](research/v1_archive/ARCHIVE_NOTE.md)，旧 tag `assignment-one` 不移动。
完整整合验收见 [最终补充报告](report_v2.md) 和 [验收方案](research/V2_PROTOCOL.md)；
前三轮详情见 [研究目录](research/README.md)。

```powershell
# 原课程裁判，未指定 --time 时使用默认 5 秒，两局换色
python arena.py gomoku_ai.py random_ai.py --board 15 --win 5 --games 2 --quiet
# GUI 使用正式 v2；默认人执黑，正式 AI 执白
python main.py --gui --ai-white gomoku_ai.py
```

CLI/GUI 默认和内置 Alpha-Beta 选项均指向正式 v2；`assignment-one` 保持原样，
拟发布新的 `assignment-one-v2` tag，实际提交／推送状态见发布记录。大 K 平滑评分不进入正式入口。

**已知边界（2026-10-05）：** 常规验收通过不等于共享层全部正确。
原裁判存在超时竞态、超时线程不终止、`nan/inf` 参数异常和同名比分合并；
裁判接受 list，而本程序按协议要求 tuple；CLI 自动棋谱保存失败会改变退出码。
六项均已补充复现，**尚未修复**，详见[共享层限制与交付范围](research/SHARED_BOUNDARIES.md)。
课程原文件与冻结 AI 不因本轮文档更正而修改。

### 大 K 评分研究候选（另行核验）

`gomoku_ai_large_k.py` 以 v2 快照后端为基础，只对 K≥6 的走廊战略评分做平滑修正；
显示名为 `WindowSearchLargeK`。它不是 v2 同树加速数据中的版本，
不能把评分研究的分值/胜负混入旧实验。原评分、最小阈值修正和平滑版的对照见
[大 K 研究结果与核验清单](research/LARGE_K_RESULTS.md)、
[冻结方案](research/LARGE_K_PROTOCOL.md)。可用外部 AI 入口试玩：

```powershell
python main.py --gui --board 15 --win 7 --ai-white gomoku_ai_large_k.py
```

该文件只用于大 K 评分研究；正式入口、CLI/GUI 默认和课程 tag 均不使用它。

## 快速运行

在 `assignment1` 目录中运行，以下 `python` 指向你安装的 Python ≥3.10。先用 `python --version` 确认解释器；运行 GUI 或完整测试前可用 `python -c "import tkinter; print(tkinter.TkVersion)"` 检查 Tk。

Windows 上若命令立即返回且没有版本输出，请用 `Get-Command python -All` 检查是否选中了 WindowsApps 占位入口，改用已验证的解释器绝对路径。完整验收还需要该解释器能启动自身的隔离子进程；应用内嵌 Python 不能仅凭版本号视为完整的验证环境。2026-10-05 本机 Python 3.12.14 / Tk 8.6.12 的 222 项干净目录回归通过，最终验收结果见[发布记录](research/RELEASE.md)。

```powershell
# 图形界面：鼠标落子，侧栏设置模式、棋盘、连珠数、时间和双方 AI
python main.py --gui

# 人机对战：人执黑，AI 执白
python main.py

# 人人对战：输入 row col，例如 4 4；输入 q 退出
python main.py --mode hvh --board 9 --win 4

# 人机对战：人执白
python main.py --mode hva --human white --board 9 --win 4 --time 1

# 自己的 AI 对随机 AI
python main.py --mode ava --ai-white random_ai.py --board 15 --win 5 --time 1

# 自我对战
python main.py --mode ava --board 9 --win 4 --time 0.1 --quiet

# Alpha-Beta 对 MCTS / UCT
python main.py --mode ava --ai-white mcts_ai.py --board 9 --win 4 --time 1

# 也可用内置短名选择 PVS、MCTS、基线或随机 AI，并保存 CLI 棋谱
python main.py --mode ava --ai-black pvs --ai-white random --board 9 --win 4 --time 0.1 --save-record pvs-match.json

# Alpha-Beta 对防守型贪心基线
python main.py --mode ava --ai-white defensive_ai.py --board 15 --win 5 --time 0.1

# 加载任意符合协议的本地 AI 文件
python main.py --mode ava --ai-black gomoku_ai.py --ai-white "D:\path\other_ai.py"
```

`--board N --win K` 要求 `3 <= K <= N`，覆盖作业要求的 `5 <= N <= 15`。`--time` 为每步时限，默认 5 秒。黑棋 `X` 先行，白棋 `O` 后行。输入错误或格子已被占用时可以重新输入。

### CLI 操作

- `python main.py --help` 查看中文参数说明和默认值。
- `--ai-black` / `--ai-white` 接受 `alpha-beta`、`pvs`、`mcts`、`defensive`、`random`，也接受本地 `.py` 路径。
- 人类回合输入 `help` 查看说明，`board` 重画棋盘，`save [文件]` 保存当前棋谱；省略文件名时写入当前目录的 `gomoku_record.json`，含空格的路径可加引号。以上命令不消耗回合。
- `--save-record 文件.json` 在完成、取消或协议判负后保存已落下的合法动作，可用 GUI 回放；该参数只用于 CLI，GUI 使用保存按钮。

### GUI 操作

图形界面会标出最后一手和获胜连线，支持合法落点悬停预览及可选的棋子手数。侧栏按对战模式、人类棋色禁用不适用的设置；设置在“开始 / 重新开局”时应用。状态栏显示本局实际的“棋色 · 人类/AI 名称 · 状态”，不随尚未应用的设置改变；暂停和获胜时也显示实际参与者。内置 AI 选项包含 PVS 搜索对照，和 CLI 共用映射。

AI 在后台思考，界面显示已用时间与每步预算；进度动画表示计算正在进行，不是完成百分比。重新开局丢弃旧局结果，暂停在当前 AI 已开始的一步完成后生效。侧栏的棋谱支持滚动；打开 JSON 棋谱后用“上一步 / 下一步 / 到末尾”回放，双击已显示的一行可跳转到该手。“开始 / 重新开局”退出回放。`examples/` 内附真实实验棋谱。

“保存棋谱”保存当前棋盘上已有的合法落子；**回放中保存只导出当前显示的前缀，要另存完整棋谱请先点“到末尾”**。格式保存 N、K 和落子顺序，不保存 AI 名称、逐手耗时或协议判负原因；棋盘胜负由规则重放恢复。2026-09-30 的[棋谱专项核验](research/RECORDS_ACCEPTANCE.md)通过 25 项新增检查与 89 项原有回归，未修改棋谱/GUI 实现或冻结的 AI。

快捷键：**空格**暂停或继续、**Ctrl+S** 保存、**Ctrl+O** 打开；回放时用**左右方向键**前后移动。编辑设置时空格和方向键仍属于输入控件，不触发对局操作。

默认评赛 AI 使用 Minimax/Alpha-Beta、迭代加深、着法排序、置换表、最多四层威胁延伸以及按 K 自适应的窗口和开放端评分。最终优化增加了双威胁预防、完整的强制进攻候选、增量排序分数与运行时棋型缓存；大 K 配置另用自适应候选宽度和增量战略走廊评分。当前 (15,7) 自对战仍全部和棋，报告给出适用范围和对照数据。MCTS 是可选择的比较实现，通过 UCT 选择节点并执行有界模拟。

## 课程裁判与验证

`arena.py`、`random_ai.py` 从课程压缩包原样复制。

```powershell
# 与课程裁判直接对接，两局交换先后手
python arena.py gomoku_ai.py random_ai.py --board 15 --win 5 --time 5 --games 2 --quiet

# 222 项正式版及研究回归；运行 GUI 测试需要 Tk
python -B -S -m unittest -v test_gomoku test_enhancements test_search_quality test_advanced test_improvements test_pvs test_verification test_ui test_records research.test_fork_split research.test_balanced_forks research.test_snapshot_undo research.test_snapshot_study research.test_v2 research.test_large_k research.test_fork_tree_audit test_review_regressions

# 272 局报告实验：每步 0.1 秒，四种配置，每种对随机 AI 40 局
# 加上每种配置 8 局自我对战，以及深度 1、2 各 40 局对比
python -B -S benchmark.py --seed 20261005 --output research/benchmark_v2_local.json

# 重放本次正式 v2 的 272 局、检查棋色／深度覆盖及源码哈希
python -B -S -m research.verify_release

# v1 历史证据独立重放，不要求当前正式 AI 匹配旧哈希
python -B -S verify_results.py --output research/v1_verification_local.json
```

**以下是 v1 历史实验命令**，先进入 `research/v1_archive` 再执行。
重跑请指定新的输出路径，不能覆盖原 JSON；各脚本的 `--help` 列出输出参数。
这些旧数据的数值和图表不是本次正式 v2 的新实验。

```powershell

# 160 局增强实验：两个棋盘配置，成对开局并交换先后手
# 另在相同的 12 个局面上运行 6 种优化配置，共 72 次消融评估
python benchmark_optimizations.py

# 固定四层搜索的缓存对照：6 个局面，开/关缓存共 12 次测量
python benchmark_cache.py

# 新旧版本及防守基线：全新开局，0.1/0.3 秒两档预算，共 160 局
# 另做 18 个固定局面 × 4 种实现 × 5 次重复的固定深度计时，共 360 次；
# 其中当前版及其两个缓存开关共 270 次为严格同树比较
python benchmark_quality.py

# 152 局追加实验：32 局不同开局的自我对战，
# 120 局完整 AI 与三个单开关版本的同开局换色比较
python benchmark_advanced.py

# PVS 与普通 Alpha-Beta 的固定深度等值和性能对照
python benchmark_pvs.py

# 追加 48 个双方无立即胜点、无双威胁的中盘：随机测量顺序，144 对测量
python benchmark_pvs_quiet.py

# 固定种子运行五组原版裁判检查，记录输出与源码哈希
python benchmark_judge.py

# 重放 744 局并核对 A 方胜负标签；重算配对区间，核对两轮 PVS 与源码 SHA-256
python verify_results.py --output results/verification_local.json
# 如持有课程原始压缩包，再核对课程裁判和随机 AI 的字节内容
python verify_results.py --output results/verification_local.json --course-zip "D:\path\assignment-1-code.zip"

# 可选：重画报告图表；绘图库只供离线制图，游戏和 AI 不导入它
python -m pip install -r requirements-figures.txt
python plot_results.py

# 自定义实验；默认结果路径会被本次结果覆盖，所以使用独立文件名
python benchmark.py --configs 9,4 15,5 --time 1 --games 40 --self-games 8 --depths 1 2 --output results/custom.json
```

同一个 AI 文件在课程裁判中加载两次时显示名相同，裁判的比分字典会合并名字。自我对战统计由 `benchmark.py`、`benchmark_advanced.py` 按角色 A/B 和棋色记录，避免该显示名问题。追加实验的自我对战逐局更换开局；单开关对战则共用开局并交换棋色。

### 审查补强（2026-10-05）

新增的[复核记录](research/REVIEW_RESPONSE.md)区分环境限制、旧审计范围与真实测试不足。前两轮补充审计重执行 **448 棵树**，核对全部 **1,344 条**完成的搜索记录，并拒绝篡改分值的副本；旧研究源码和 JSON 不覆盖。`test_review_regressions.py` 将 K=7 的有限步测试明确限定为“前 50 手未输”的 smoke test，不作为必胜或整体棋力证据。包括 25 项棋谱专项和 13 项本轮新增检查的 **222 项回归**全部通过；发布前的人工核验范围见最终补充报告。

```powershell
python -B -m unittest -v research.test_fork_tree_audit test_review_regressions
# 以下命令先进入 research/v1_archive；必须指定新的输出文件
python -B -m research.verify_fork_trees --output research/fork_trees_local.json
```

发布提交同时包含实现、报告、研究证据与其引用文件，不采用只提交 README 的方式。旧
`assignment-one` 已核对无 README 断链，不能移动它来补入新材料。

### v1 的干净目录验收（历史）

从 Git 暂存内容导出的独立目录已通过 **89 项测试**（无跳过）和 **744 局数据审计**；另有 11 项实际调用检查，覆盖三种 CLI 模式、双方人类棋色、外部 AI、独立 AI 文件、真实 Tk 棋谱回放及默认 5 秒课程裁判。导出目录不含课程 ZIP/PDF、缓存或本机笔记，子进程以 `-S` 关闭自动 site 包加载。

证据：[测试日志](results/unit_tests_clean.txt)、[数据审计](results/verification_clean.json)、[验收命令与结果](results/submission_acceptance.json)；详细说明见 [附录 A.9](report_appendix.md#a9)。这是 v1 提交包的历史验收，不是替换入口后的 v2 验收。正式 v2 的最终干净目录、课程实验和发布状态见 [发布记录](research/RELEASE.md)。

### 正式 v2 的最终验收（2026-10-05）

新的 Git-index 干净导出通过 **222 项测试，无跳过**；另通过真实 CLI 三种模式、
GUI 正式 AI 双棋色及回放、独立文件，以及 **8 局原版裁判**。
其中 4 局实际采用未指定 `--time` 的默认 5 秒。
v1 历史 744 局重放、v2 的 288 棵同树重执行和正式版新 272 局审计均通过。
源文件与候选按字节一致，课程裁判／随机 AI 与原包按字节一致。

证据：[验收 JSON](research/release_results/clean_acceptance/acceptance.json)、
[测试日志](research/release_results/clean_acceptance/unit_tests.txt)；
[失败尝试](research/release_results/failed_01/README.md)保留。
人工核验与自动验收分开登记；新 commit、tag 和推送未完成前，不视为已发布。
后续[共享层专项复核](research/SHARED_BOUNDARIES.md)确认六项边界问题，
不改写上述成功样本，也不据成功样本声称“裁判／CLI／GUI 所有边界无问题”。

## 文件说明

| 文件 | 用途 |
| --- | --- |
| `gomoku_ai.py`、`gomoku_ai_v2.py` | 正式 v2 与字节一致的冻结参考；课程裁判加载前者，含可选 MCTS 类 |
| `gomoku_ai_large_k.py` | 大 K 平滑评分研究候选，不接入正式默认 |
| `pvs_ai.py` | 与 `gomoku_ai.py` 同目录加载的 PVS 搜索实验版本，不是正式评赛入口 |
| `gomoku_game.py` | 棋盘状态、合法落子、四方向胜负和和棋判定 |
| `main.py`、`gui.py`、`ai_profiles.py`、`start_gui.cmd` | 命令行/图形界面、共享内置 AI 选项与 Windows 启动入口 |
| `mcts_ai.py`、`defensive_ai.py` | MCTS 对战适配器和独立贪心防守基线 |
| `records.py`、`examples/` | 棋谱存取、回放验证及示例 |
| `arena.py`、`random_ai.py` | 课程提供的原始裁判和随机对手 |
| `test_gomoku.py`、`test_enhancements.py`、`test_search_quality.py`、`test_advanced.py`、`test_improvements.py`、`test_pvs.py`、`test_verification.py`、`test_ui.py` | 89 项自动化测试，含独立战术、增量状态、PVS 一致性、审计反例及界面操作 |
| `benchmark.py` | 可复现实验；使用课程裁判的调用、计时和胜负判断 |
| `benchmark_optimizations.py` | 强对手、MCTS、深度对战，以及逐项关闭优化的消融实验 |
| `benchmark_cache.py`、`results/cache_fixed_depth.json` | 完成固定深度后的缓存性能与分值一致性对照 |
| `benchmark_quality.py`、`results/quality*.json` | 新旧版本对战、按开局配对的区间估计，以及当前版三个配置的同树耗时对比 |
| `benchmark_advanced.py`、`results/advanced*` | 不同开局自我对战、单开关对战及按开局配对的区间 |
| `benchmark_pvs.py`、`results/pvs_exploration.json` | PVS 与普通 Alpha-Beta 的固定深度等值和性能对照 |
| `benchmark_pvs_quiet.py`、`results/pvs_quiet.json` | 追加去重的安静中盘，排除双方立即胜点和双威胁，随机测量顺序并按配置汇总 |
| `benchmark_judge.py`、`results/arena_checks.json` | 五组原版裁判的固定种子调用、输出与源码哈希 |
| `baselines/previous_ai.py` | 本项目上一增强版本的冻结代码，仅用于可复现比较 |
| `results/previous_losses.json` | 上一版本的 7 局失利记录，仅作问题分析 |
| `results/benchmark.json` | 实验环境、源文件哈希、随机种子、每局每步原始记录 |
| `results/benchmark.csv` | 按配置、棋色、深度汇总的结果 |
| `results/optimizations.json`、`results/optimizations.csv` | 增强对战的原始记录与汇总 |
| `results/optimizations_ablations.json` | 优化消融的固定局面、参数、落子和搜索统计 |
| `results/arena_checks.json`、`results/unit_tests.txt`、`results/unit_tests_review.txt`、`results/unit_tests_ui.txt` | 原版裁判检查、先前 59/69 项及当前 89 项测试日志 |
| `verify_results.py`、`results/verification_review.json`、`results/verification.json` | 当前扩展审计与先前输出；重放 744 局并核对标签、汇总、配对、区间、时限、源码及两轮 PVS |
| `results/unit_tests_clean.txt`、`results/verification_clean.json`、`results/submission_acceptance.json` | Git 导出的干净目录测试、审计与实际调用验收；不覆盖原始实验 |
| `plot_results.py`、`figures/` | 从 JSON 重画的对照图，PNG 和 SVG 两种格式 |
| `report.md`、`report_appendix.md` | 正文保留作业核心内容与决策；附录保留详细实验和证据；进一步研究作为计划 |
| `report_v2.md`、`research/RELEASE.md`、`research/release_results/` | v2 研究复测、限定范围人工核验、正式课程实验和发布验收，与 v1 证据分开 |
| `research/v1_archive/` | 可执行的 v1 历史审计环境，不改变旧 `assignment-one` |
| `requirements.txt` | 运行环境说明，无需安装包 |
| `.gitattributes` | 保留源码和已绑定哈希的开局文件字节，避免检出换行转换破坏实验哈希 |

评赛入口是 `assignment1/gomoku_ai.py` 中的 `GomokuAI` 类；其构造函数和 `get_move` 签名与讲义一致。计时基于墙钟，预留返回余量；机器调度与负载仍会影响实际完成深度。自定义极小时限无法消除操作系统抢占带来的延迟。

`gomoku_ai.py` 可独立复制加载；使用 `mcts_ai.py` 或 `pvs_ai.py` 时需要与 `gomoku_ai.py` 保持同目录。增强实验的配置开关仅用于对照实验：`use_transposition`、`use_threat_search`、`use_pattern_eval`、`use_move_ordering`、`iterative_deepening`、`use_fork_defense`、`use_incremental_ordering`、`use_line_cache`，均不改变课程要求的构造函数。

`use_fork_defense` 是双威胁攻防组合开关，同时控制己方双威胁进攻的候选/快捷胜判与对手双威胁的预防性筛选；报告按组合效果解释该项消融。

`verify_results.py --course-zip` 的可选参数应指向课程提供的原始压缩包，例如
`.\assignment-1-code.zip`；课程压缩包和讲义 PDF 不属于提交目录。实验结果中的 `*.log` 与控制台快照同样只用于本地排查，已由 `.gitignore` 排除。
