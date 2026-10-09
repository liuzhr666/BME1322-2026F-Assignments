# 正式 v2 发布验收：第一次未通过

日期：2026-10-05。从 Git 暂存区导出的干净目录执行完整 222 项测试：
221 项通过，一项研究 AST 测试失败；未继续签署 CLI、GUI 或裁判额外验收。
原始[测试日志](unit_tests.txt)、[验收状态](acceptance.json)、
[启动输出](acceptance_run.txt)、[导出哈希](export_manifest.json)及
[原测试源文件](test_snapshot_undo_before.py)保留，不用成功日志覆盖。

失败项是 `research.test_snapshot_undo` 中
`test_public_search_source_differs_only_in_position_constructor`：
它只把研究类 `SnapshotPosition` 归一化成 `_Position`，
没有处理升格后正式实现中的 `_SnapshotPosition`。
两边其余公开搜索代码没有差异，失败属于正式入口版本假设未更新。

修复仅在当前测试的构造器名字归一化中加入 `_SnapshotPosition`，
仍逐项比较其他 AST；不是删掉对照或允许任意搜索变更。
旧测试在 `v1_archive` 中保持原字节，冻结 AI、评分、战术逻辑、
实验 JSON 均不修改。另从新的 Git-index 目录完整重跑，
本次失败不计作最终通过。
