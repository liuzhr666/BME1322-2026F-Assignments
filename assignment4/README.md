# Assignment 4：医学数据分类与回归

## 阅读入口

- [实验报告](report.md)：基线对齐、SVM、回归树与岭回归、四项消融、树种子与讲义口径的补充对照、实验日志、AI 使用声明。
- [三题简答](analysis.md)。
- [全部生成表](results/tables.md) 与 [原始实验记录](results/summary.json)。

## 一键复现

使用 Python 3.13.9，在本目录运行：

```text
python -m pip install -r requirements.txt
python main.py --data-dir ../../assignment4-data
python -m unittest -v test_experiments.py
```

数据目录需要课程提供的 `heart_cleveland.csv`、`splits.json`、`baselines.py`，这些文件不在仓库里。不传 `--data-dir` 时，程序会在仓库旁和作业目录旁查找 `assignment4-data/`。

`report.md`、`analysis.md`、`results/` 下的表和 `figures/` 下的图都由 `main.py` 生成；报告文字写在 `reporting.py` 里，改文字后重跑即可。

## 文件

| 文件 | 内容 |
| --- | --- |
| `classify.py` | Task A：线性核与 RBF 核 SVM 的扫描 |
| `regress.py` | Task B：回归树的预剪枝与后剪枝、岭回归、Lasso 对照 |
| `ablations.py` | 四项消融（含 `ca`、`thal` 的单列消融与固定 RBF 核宽度的对照），以及树种子和讲义口径两项补充对照 |
| `common.py` | 数据读取、固定五折、折内预处理和指标计算 |
| `figures.py`、`reporting.py` | 生成图、表、报告和三题简答 |
| `test_experiments.py` | 14 项测试 |

## 实验协议

使用课程固定五折；中位数填补与标准化只在训练折上拟合；分类 AUC 使用连续分数；回归 RMSE 与官方脚本一致，先平均逐折 MSE 再开方。后剪枝路径由各折训练集生成。扫描最优是同一五折上的验证均值最优。

## 测试

14 项测试覆盖：非 UTF-8 环境下的官方基线调用、使用相同数值 gamma 重新拟合的删列对照、与官方基线的 19 项指标对齐、折的覆盖与隔离、预处理和剪枝路径只用训练折、连续分数 AUC 的独立计算、由保存的折外预测重算指标、训练均值参考线、回归转分类、补充对照的重新拟合（分层与不分层各 10 次划分、30 组树种子与深度组合），以及 Markdown 链接和三题句数。
