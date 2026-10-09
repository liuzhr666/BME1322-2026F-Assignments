# 正式 v2 发布证据（2026-10-05）

- `plan.json`：新课程实验执行前冻结的方案与源码哈希。
- `benchmark_v2.json` / `.csv`：272 局、4,262 次计时落子的原始记录与汇总。
- `benchmark_verification.json`：独立规则重放、网格／棋色、结果与源码核对。
- `clean_acceptance/`：第二次 Git-index 导出的 222 项回归与额外实际调用验收。
- `failed_01/`：第一次回归的 221 项通过／一项 AST 版本假设失败及原测试。
- `export_launch_failure.json`：更早的 PowerShell 重定向启动错误，无测试执行。
- `source_boundary_check.json`：版本、旧 tag 与课程原包字节核对。
- `export_manifest*.json` / `clean_export_context*.json`：
  各次导出时的文件清单与本地路径；成功验收使用第二次清单，
  不是给以后修改过的报告或新证据套用旧全目录哈希。

不覆盖 v1 或 2026-09-30 的研究 JSON。自动验收不代填人工复选框，
少量裁判局不作为一般棋力证据；Git 发布状态以 [RELEASE.md](../RELEASE.md) 为准。

**后续范围更正：** 本目录的 `final_package_check.json` 保留补充复核前的
包装结论，不覆盖它来掩盖时间顺序。此后另存的
[共享层复核](../SHARED_BOUNDARIES.md)确认六项尚未修复的问题，
不能再将本目录的通过描述成“所有边界无问题”。

## 复核

在 `assignment1` 中用标准 Python ≥3.10；完整界面测试还需要 Tk：

```powershell
# 不重跑计时实验：重放正式 v2 的新棋谱并检查其源文件版本
python -B -S -m research.verify_release

# 原记录不会被以下历史复核覆盖
python -B -S verify_results.py --output research/v1_verification_local.json
```

完整 222 项模块命令见 [作业 README](../../README.md)。
历史树审计先进入 `research/v1_archive`，调用原 verifier 的函数，
将返回值另存新文件，不覆盖原 `verification.json`。

重做发布验收时，重新从 Git index 导出到新目录，并为该次导出的字节
生成新的 SHA-256 清单，置于导出目录的
`assignment1/research/release_results/export_manifest.json`；
清单本身不自哈希，不能复用本页旧导出清单冒充新目录。
然后在导出目录的 `assignment1` 中运行
`python -B -S -m research.accept_release --output <新的证据目录>`。
最终归档的报告状态更新另做包装核对，不声称重跑了历史性能或内存测量。
