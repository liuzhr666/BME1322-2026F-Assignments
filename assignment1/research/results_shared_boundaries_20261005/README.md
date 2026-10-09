# 共享层边界证据（2026-10-05）

`verification.json` 和 `run.txt` 保存本次六项问题的复现。
各项 `confirmed=True`、`fixed=False`；运行成功是“问题已确认”，
不是修复完成或额外合规测试通过，不并入 222 项回归。

[verification_clean_02.json](verification_clean_02.json) 和
[run_clean_02.txt](run_clean_02.txt) 是新的 Git-index 干净目录复现；
同样确认六项而非修复。没有 `.git` 的导出不能现场核对 tag，
该项在源仓库另行检查，不伪造为导出内已核验。
[首次导出失败](failed_clean_01/README.md)来自诊断脚本原先假定存在 `.git`，
修正诊断脚本后另建导出重跑，生产代码没有改变。

干净目录另行重放 [v1 的 744 局](v1_record_recheck.json) 和
[v2 的 272 局](v2_record_recheck.json)，历史数据、哈希及汇总仍通过。
本轮没有重新执行 222 项完整回归或重测旧性能／内存；
原验收绑定的 280 个 Python／JSON 文件字节均保持一致。

- 竞态：控制线程／时钟交错，不能当作真实调度发生率或 AI 净计算时间。
- 超时线程：真实看门狗及隐藏 Tk 两次重开；全部测试 AI 线程事后释放并 join。
- 非有限参数／同名比分／类型不一致／自动保存：真实临时 AI、CLI／Tk／文件错误。
- 临时 AI 是专门的边界反例，不是正式 v2，不混入正式实验局数与胜负统计。

代码、归属、交付影响和未实施的修复计划见
[SHARED_BOUNDARIES.md](../SHARED_BOUNDARIES.md)，版本／发布状态见
[RELEASE.md](../RELEASE.md)。旧验收及实验 JSON 不改，
课程原裁判、正式 AI、冻结候选、旧 tag 保持原样。

在 `assignment1` 中复核时指定新的输出文件：

```powershell
python -B -S -m research.check_shared_boundaries --output research/shared_boundaries_repeat.json
```

完整反例需要 Tk 和能启动自身子进程的 Python，不能用缺 Tk 的解释器
声称已完成 GUI 反例。后续干净目录复核及包装检查会另存证据，
不覆盖第一次观测值或旧发布判断。
