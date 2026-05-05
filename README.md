# 原论文仿真代码

这个目录目前没有发现作者公开的原始代码仓库；这里提供的是按本地 PDF 中 Algorithm 1 和式 (6)(7) 重建的独立仿真实现，用来复现论文 Fig. 1 的连续时间随机过程和 ODE 对照曲线。

论文信息：

- Lili Su, Martin Zubeldia, Nancy Lynch. *Collaboratively Learning the Best Option on Graphs, Using Bounded Local Memory*. Proc. ACM Meas. Anal. Comput. Syst. 3(1), Article 11, 2019.
- arXiv: <https://arxiv.org/abs/1811.03968>
- MIT CSAIL PDF: <https://groups.csail.mit.edu/tds/papers/Su-Lili/1811.03968.pdf>

## 运行

默认参数对应论文 Fig. 1：

- `N = 200`
- `lambda = 1`
- `mu = 0.2`
- `p1 = 0.8, p2 = 0.4`
- 初始条件 `(y0, y1, y2) = (1, 0, 0)`

运行：

```powershell
python .\paper_simulation.py
```

输出：

- `outputs\figure1.csv`：ODE 与随机样本路径数据
- `outputs\figure1.svg`：无需 matplotlib 的矢量图

## 常用参数

```powershell
python .\paper_simulation.py --graph complete --trajectories 5 --seed 7
python .\paper_simulation.py --graph ring --degree 20
python .\paper_simulation.py --reward-probs 0.8,0.4,0.2 --initial 1,0,0,0
python .\paper_simulation.py --t-max 30 --dt 0.05 --output-prefix longer_run
```

支持的图：

- `complete`：完全图，默认选项
- `cycle`：环图
- `ring`：规则环格，使用 `--degree` 指定偶数度

## 实现对应关系

`paper_simulation.py` 中的 `simulate_once` 实现论文 Algorithm 1：

1. 所有 agent 的本地时钟是速率为 `lambda` 的 Poisson 过程；等价地，总事件率为 `N * lambda`，每次事件均匀选择一个 agent 更新。
2. 若 agent 当前记忆状态 `M = 0`，以概率 `mu` 均匀随机选择一个 arm，否则按邻居推荐选择。
3. 若 `M != 0`，直接按邻居推荐选择。
4. 若选择 `c = 0`，不拉臂、不更新；若 `c > 0`，按 Bernoulli(`p_c`) 产生奖励，奖励为 1 时将记忆更新为 `c`。

`solve_ode` 实现论文式 (6)(7)，用四阶 Runge-Kutta 积分生成确定性均场轨迹。
