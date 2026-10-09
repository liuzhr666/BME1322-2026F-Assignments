# 保留的失败尝试

2026-09-30 首次干净目录导出遗漏 `baselines/development_openings.json`。
163 项测试中两项原有审计测试报缺文件，其余测试通过；
17 项 v2 专项（含真实 Tk 外部候选对局）均通过。
执行在测试阶段停止，未运行本次计时/内存/裁判验收。

`plan.json` 和 `unit_tests.txt` 是原始记录；`acceptance.json` 明确记录失败。
`study_v2_at_attempt.py` 保存当时的执行脚本，哈希对应失败方案的
`research/study_v2.py`。此目录不是通过证据，不覆盖或改写其中的原 JSON。
修复只补齐已跟踪 JSON 的导出白名单，不改 AI、旧数据或旧测试。
完整重跑输出另存 `../results_v2/`。
