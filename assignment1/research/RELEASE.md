# v2 正式提交版整合记录

整合及人工核验日期：2026-10-05。实验材料原完成日期为 2026-09-30。

## 版本选择

提交者确认 **v2 快照撤销作为正式实现，大 K 平滑评分仅保留研究**。
课程固定入口 `assignment1/gomoku_ai.py` 已按字节采用 `gomoku_ai_v2.py`，
SHA-256 为 `0b0c991c1d3cf4ccb54edfed2595bcadc80220b72cb86e13b285c48b88d17d9a`。
CLI/GUI 默认、`alpha-beta` 短名均加载该路径，界面标记为“v2 快照版”。
大 K 研究文件没有进入默认映射。

原 tag `assignment-one` 保持不动，拟使用新的 `assignment-one-v2`。
具体 commit、tag 和推送状态以 Git 实际结果为准；本页不把计划写成已发布。

## 人工核验范围

提交者已阅读候选报告、冻结方案并检查搜索、完整轮次提交、超时兜底、
快照字段/LIFO/异常恢复、MCTS 未改用快照；进行了单次正常/短预算调用、
两层嵌套撤销和一组同树记录抽查，认可 AI 辅助披露。
完整范围和观察值记录在 [report_v2.md](../report_v2.md#51-人工核验2026-10-05)。

提交者使用 LibreOffice Python 3.12.13（无 Tkinter），未重新执行 GUI、
棋谱或逐项重跑 163 项候选测试。作者的 Tk 与隔离子进程自动验收另计，
不登记为提交者的人工操作。

## 历史保护

正式文件替换前建立 [v1 冻结副本](v1_archive/ARCHIVE_NOTE.md)，
原 `gomoku_ai.py` SHA-256 仍为
`d716e6e5b07fec65b1857a78dbfae992c49df3a58d2ec0af2cd13b2def1852ca`。
在副本中已重放 744 局、14,973 次计时落子和 288 个 PVS 配对。

旧计划、原 JSON、失败记录不改写；旧脚本应在冻结目录中运行，
当前正式文件不应被拿来匹配 v1 的旧源码哈希。
根目录的 v1 数据审计入口指向该冻结数据/源码目录。

## 验收状态

入口相关 67 项预检及第二次最终干净目录验收均已通过。
这些结果只覆盖当时的正常输入和路径。
随后补充严格复核确认共享层六项边界问题，**尚未修复**；
不再把既有通过写成全链路边界正确，Git 发布尚未执行。

### 正式 v2 课程实验

2026-10-05 按执行前冻结的[方案](release_results/plan.json)，运行 272 局：
对随机 AI 160 局（四种 N/K，每棋色各 20 局）、自我对战 32 局、
深度 1/2 比较 80 局。独立规则重放 4,262 次计时落子，核对完整网格、
棋色、胜负、汇总及源码哈希，记录中的协议失败为 0。
结果见[原始 JSON](release_results/benchmark_v2.json)、
[汇总 CSV](release_results/benchmark_v2.csv)、
[审计](release_results/benchmark_verification.json)；报告正文 3.1 列出正式实验表。

大 K 自我对战依然全部下满和棋；不将随机对手上的满胜率当成一般棋力证明，
也不直接用这批绝对耗时与不同种子的 v1 数据推断快照加速幅度。

### 最终干净目录

从 Git 暂存区用 `git checkout-index --all` 导出 405 个当时准备提交的文件，
逐文件核对 SHA-256。目录不含课程附件、缓存或根目录未跟踪 AI；
子进程全部 `-B -S`，独立正式文件额外使用 `-I`，移除 `PYTHONPATH`。

| 检查 | 实际结果 |
| --- | --- |
| 完整回归 | 222 项，失败／错误／跳过均 0；子进程墙钟 116.47 秒 |
| CLI／GUI／独立文件 | 三种模式、双方人类棋色、外部 AI、真实 Tk 正式路径及保存／导入／回放通过 |
| 原版裁判 | 8 局、182 次计时调用，协议失败 0；4 局默认 5 秒，4 局短预算／边界 |
| 冻结 v1 | 744 局、14,973 次计时落子、288 个 PVS 配对重放／复核通过 |
| 冻结 v2 研究 | 89 个绑定文件哈希一致，288 棵树重执行通过；不重测旧墙钟或内存 |
| 新实验审计反例 | 覆盖、胜者、胜负标签、计时界和汇总的五类篡改副本均拒绝 |
| 版本／课程原包 | 正式 v2 等于冻结候选；大 K 候选未改变；原版裁判及随机 AI 字节一致；旧 tag 不变 |

[验收记录](release_results/clean_acceptance/acceptance.json)、
[222 项日志](release_results/clean_acceptance/unit_tests.txt)、
[导出清单](release_results/clean_acceptance/export_manifest.json)、
[源码边界](release_results/source_boundary_check.json)保存实际结果。
后续仅更新报告中的已完成状态、加入验收证据及包装核对，
不改变已经测试的 Python 源码或既有实验字节。

首次完整回归的一项研究 AST 测试仍假定正式构造器为 v1；
增加 v2 构造器的名字归一化后，其他 AST 比较未放宽，
并另建目录完整重跑。原失败日志／原测试见[失败记录](release_results/failed_01/README.md)，
旧测试在冻结副本中不改。一次测试启动前的 PowerShell 重定向错误也留档。

## 共享层补充复核与更正（2026-10-05）

提交者维持版本选择，但更正“v1 没有确定性协议问题”的表述：
v2 核心搜索／快照撤销未发现阻止升级的问题，共享裁判／CLI／GUI 则存在
六项已确认边界问题。具体为超时竞态、超时线程未终止、原裁判非有限时间
参数异常、同名比分合并、list／tuple 不一致、自有 CLI 自动保存改变退出码。
详见[限制／归属／未实施的修复计划](SHARED_BOUNDARIES.md)。

[新增结构化复现](results_shared_boundaries_20261005/verification.json)
明确标记 `confirmed=True`、`fixed=False`。
该次自动运行确认问题，不增加原 222 项的合规通过数，
不覆盖旧验收／包装 JSON，也不登记为提交者本次手工操作。
受控竞态不用于估计发生率；真实 Tk 反例退出前已清理测试 AI 线程。
生产源码、冻结 AI 和旧 tag 均不变。
六项亦在[新 Git-index 干净目录](results_shared_boundaries_20261005/verification_clean_02.json)
复现；原 280 个验收绑定的 Python／JSON 文件字节不变，
v1 744 局与 v2 272 局重放仍通过，本轮未重跑完整 222 项或旧性能实验。
首次诊断导出缺少 `.git` 的启动失败已留档，修正的只是诊断脚本环境假设，
导出内不冒充现场核对了 tag；来源仓库的旧 tag 另行核对。

原 `release_results/final_package_check.json` 是补充复核前的包装判断，
不是新增六项边界无问题的证明。报告、README 与当前交付说明
已按补充复核收窄结论；若以后修复运行层，另行保存改动与复测证据。

## Git 发布状态

新 commit、新 tag、推送均**尚未执行**。
拟使用提交消息 `feat(assignment1): release snapshot v2`，
交付 tag 为 `assignment-one-v2`；等待提交消息及推送确认，
不移动或覆盖 `assignment-one`，也不使用强制推送。
