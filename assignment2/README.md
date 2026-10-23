# Assignment 2：手写数字分类

使用 NumPy 实现像素 Bernoulli 朴素贝叶斯和小型手工贝叶斯网络。最终网络采用 12 个五值区域特征、4 条水平依赖边和 4 条垂直依赖边，由固定验证划分上的结构比较选定。

| 模型 | 测试集 Accuracy | 测试集 Macro F1 |
| --- | ---: | ---: |
| 像素朴素贝叶斯 | 84.33% | 84.16% |
| 横纵混合贝叶斯网络（最终模型） | 78.13% | 77.80% |
| 水平贝叶斯网络（结构对照） | 75.62% | 75.25% |
| 同特征独立模型（消融对照） | 71.62% | 70.86% |

结构比较使用官方训练集中的 50,000 张图像拟合、10,000 张图像验证，按类别比例分层，随机种子为 `20261013`。两种候选网络各有 8 条特征边和 1,769 个自由参数，均使用 `alpha=1.0`。横纵混合结构的验证集 Macro F1 为 76.666%，水平结构为 73.370%。测试集结果使用完整的 60,000 张训练图像重新拟合。

结构选定后，另用种子 1–5 加上原种子 20261013，共做 6 次分层划分检查。混合结构的验证集 Macro F1 每次均高于水平结构，领先 2.67–3.30 个百分点，平均 2.97 个百分点；该检查没有改变结构选择。逐次结果见 [`results/sensitivity.md`](results/sensitivity.md)。

## 运行

需要 Python 3.10 或以上。将课程提供的 `assignment2-data.zip` 解压到课程仓库的同级目录，保留 `mnist/manifest.json` 和四个 `.gz` 文件。在仓库根目录执行：

```powershell
python -m pip install -r assignment2/requirements.txt
python assignment2/structure_experiment.py --data-dir ../assignment2-data/mnist
python assignment2/main.py --data-dir ../assignment2-data/mnist
python assignment2/sensitivity_experiment.py --data-dir ../assignment2-data/mnist
python assignment2/design_evidence.py --data-dir ../assignment2-data/mnist
python assignment2/diagnostics.py --data-dir ../assignment2-data/mnist
python -m unittest discover -s assignment2 -p test_models.py -v
```

上述五条实验命令都支持 `--data-dir` 和 `--output-dir`。默认将结果写到本目录的 `results/` 和 `figures/`；运行前校验数据 SHA-256。固定数据、结构和划分可重现相同预测与指标。

模型输入为原始 `(n_samples, 784)` 像素，范围 0–255，预处理在模型内部完成。两个核心模型文件均可单独导入，预测返回 0–9 的整数数组。

## 文件

| 文件或目录 | 内容 |
| --- | --- |
| `naive_bayes.py` | `NaiveBayesClassifier(alpha=1.0)` |
| `bayes_net.py` | `BayesNetClassifier(alpha=1.0)`、`extract_features(X)` 和两个手工结构 |
| `main.py` | 主模型全量训练、测试、同特征消融及绘图 |
| `structure_experiment.py` | 分层验证、等规模结构比较、配对统计及结构图 |
| `sensitivity_experiment.py` | 验证集上的平滑系数与 NB 二值化阈值敏感性，以及 6 次划分下的结构比较 |
| `design_evidence.py` | 只用训练集计算阈值与边设计的事后检查统计 |
| `diagnostics.py` | 测试集上 NB 概率连乘的数量级与两个模型错误预测的置信度 |
| `mnist_loader.py` | 课程提供的 IDX 加载器 |
| `test_models.py` | 13 项概率、数据接口、批次、重复训练、DAG、划分和指标测试 |
| `report.md` | 实验报告、推导、结构说明、结果与误差分析 |
| `manual_review.md` | 本人对公式、代码与结果的核验记录 |
| `figures/` | 特征提取、完整 DAG、结构对比、混淆矩阵及误分类图；PNG 与 SVG |
| `results/metrics.json`、`metrics.md` | 主实验指标、逐类统计、混淆计数、配对分析与特征样例 |
| `results/structure_metrics.json`、`structure_metrics.md` | 两种结构的验证与测试结果、划分信息和配对统计 |
| `results/sensitivity.json`、`sensitivity.md` | 不同 α、二值化阈值和划分下的验证集 Macro F1 |
| `results/design_evidence.json`、`design_evidence.md` | 训练集密度分布、状态占比与 17 对相邻区域的条件互信息 |
| `results/diagnostics.json`、`diagnostics.md` | NB 连乘数量级与错误预测置信度 |
| `results/predictions.npz` | 主实验的标签与逐图预测 |
| `results/structure_predictions.npz` | 结构实验的拟合与验证索引、标签及逐图预测 |
| `results/confusion_*.csv` | 主模型的混淆矩阵；行是真实类，列是预测类 |

训练与评估数据由课程数据包提供。方法、资料来源及 AI 辅助范围见[报告](report.md)。
