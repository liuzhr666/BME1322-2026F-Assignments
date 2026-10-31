# Assignment 3：血糖调控智能体

从相同的随机交互数据实现“经验模型 + 同步价值迭代”和表格 Q-Learning，并完成离线评估、数据量消融、在线探索对比。主训练种子为 2026；两种方法在 B2–B9 上的策略一致率为 100%，500 条独立评估轨迹的平均无折扣回报均为 89.7132。

## 复现

需要 Python 3.10 或以上。将课程原始 `glucose_env.py` 和 `sanity_check.py` 放在仓库根目录，或放在仓库同级的 `assignment3-data/` 中；这两个课程文件不属于提交内容。以下命令从仓库根目录运行，使用同级目录方案：

```powershell
python -m pip install -r assignment3/requirements.txt
python assignment3/main.py --env-dir ../assignment3-data
python -m unittest discover -s assignment3 -p test_agents.py -v
python ../assignment3-data/sanity_check.py
```

本机验证时将 `python` 替换为 `& 'D:\anaconda\python.exe'`，避免 Windows Store 占位程序。若两个课程文件就在仓库根目录，则运行 `python assignment3/main.py` 和 `python sanity_check.py` 即可。

默认实验包含 2000 条离线训练轨迹、每个策略 500 条贪心评估轨迹、两种探索方式各 5 个种子且每种子训练 2000 回合，以及报告第 5 节的 5 个补充训练种子。`main.py` 生成报告使用的全部图表及数值表，结果写入 `figures/` 和 `results/`，不保存原始轨迹或模型权重。`--output-dir` 可以指定另一个输出目录进行复现核对。`--online-episodes` 仅用于自行改变附加实验长度；重现本报告应保留默认值 2000。

## 文件

| 文件 | 内容 |
| --- | --- |
| `model_based.py` | 标准库手写计数、均值、同步价值迭代和策略提取 |
| `q_learning.py` | 标准库手写 Q 更新；离线顺序遍历和在线动作选择分开 |
| `main.py` | 采集、评估、消融、探索对比、补充种子实验及绘图 |
| `test_agents.py` | 13 项手算与边界测试，不是课程内部评分程序 |
| `report.md` | 完整实验报告、公式、图表和限制说明 |
| `analysis.md` | 两道简答，各 4 句 |
| `results/summary.json` | 汇总指标、计数、报告表格数值及数据哈希 |
| `results/tables.md` | 程序自动生成的数值表 |
| `figures/` | 访问计数、离线评估和在线学习曲线 |

## 协议解释

Part A 按讲义 §3.1 的表面 Bellman 式实现，未额外加入终止掩码；Part B 按 §3.2 对所有 `done=True` 的转移取消 bootstrap。已核对完整 7 页原始作业 PDF：第 3 页明确规定初始化返回 B1 时仍须先选动作，动作后进入 B1 才终止；第 4 页 Part A 公式未写终止边界，第 5 页 QL 接口明确要求取消终止转移的未来项。Part A 的处理仍是已披露的协议解释，不代表课程方已确认；初始化 B1 的决策价值与回合结束后的零价值需区分，详见报告 §2.3。公开 `sanity_check.py` 只证明接口可用，不能据此判断内部评分结果。报告末节列有逐项课件页码，§4.2 说明了第九章第 33 页 Regret 定义行与同页例子的符号不一致。

AI 使用范围、已完成的工具辅助核验及其限制见报告末节。
