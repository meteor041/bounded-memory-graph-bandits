# Collaboratively Learning the Best Option on Graphs

Reproduction code for the simulation in:

> Lili Su, Martin Zubeldia, and Nancy Lynch. 2019.  
> *Collaboratively Learning the Best Option on Graphs, Using Bounded Local Memory*.  
> Proc. ACM Meas. Anal. Comput. Syst. 3, 1, Article 11.

This repository contains an independent Python implementation of Algorithm 1 and the mean-field ODEs in Equations (6) and (7). It reproduces the style of Figure 1 from the paper: stochastic sample paths for the population fractions, plotted against the deterministic ODE trajectory.

**Note:** this is not an official author release. It is a clean-room reproduction based on the paper text.

## Preview

![Figure 1 reproduction](outputs/figure1.svg)

Default run parameters match the paper's Figure 1:

| Parameter | Value |
| --- | --- |
| Agents | `N = 200` |
| Clock rate | `lambda = 1` |
| Uniform sampling | `mu = 0.2` |
| Rewards | `p1 = 0.8`, `p2 = 0.4` |
| Initial condition | `(y0, y1, y2) = (1, 0, 0)` |

## Quick Start

No third-party Python package is required.

```bash
python paper_simulation.py
```

The script writes:

- `outputs/figure1.csv`: ODE values and stochastic sample paths
- `outputs/figure1.svg`: SVG plot, generated without matplotlib

## Examples

Run the default complete-graph experiment:

```bash
python paper_simulation.py --graph complete --trajectories 5 --seed 7
```

Use a regular ring graph:

```bash
python paper_simulation.py --graph ring --degree 20
```

Use three arms:

```bash
python paper_simulation.py --reward-probs 0.8,0.4,0.2 --initial 1,0,0,0
```

Run for a longer time horizon:

```bash
python paper_simulation.py --t-max 30 --dt 0.05 --output-prefix longer_run
```

## Model

The simulation follows the paper's continuous-time asynchronous update rule:

1. Each agent has an independent Poisson clock with rate `lambda`.
2. When an undecided agent wakes up, it samples a uniformly random arm with probability `mu`; otherwise it asks a random neighbor for a recommendation.
3. When a decided agent wakes up, it asks a random neighbor for a recommendation.
4. If the selected state is `0`, the agent pulls no arm. If the selected arm is `k > 0`, a Bernoulli reward with success probability `p_k` is drawn.
5. On reward `1`, the agent updates its memory to the selected arm.

The ODE solver implements Equations (6) and (7) using a fourth-order Runge-Kutta method.

## Supported Graphs

| Option | Description |
| --- | --- |
| `complete` | Complete graph, used by default |
| `cycle` | Cycle graph |
| `ring` | Regular ring lattice; set an even degree with `--degree` |

## Files

| Path | Purpose |
| --- | --- |
| `paper_simulation.py` | Simulation, ODE solver, CSV writer, and SVG plotter |
| `outputs/figure1.csv` | Default reproduction data |
| `outputs/figure1.svg` | Default reproduction plot |

## References

- Paper on arXiv: <https://arxiv.org/abs/1811.03968>
- MIT CSAIL PDF: <https://groups.csail.mit.edu/tds/papers/Su-Lili/1811.03968.pdf>
- ACM DOI: <https://doi.org/10.1145/3311082>

## Citation

```bibtex
@article{su2019collaboratively,
  title = {Collaboratively Learning the Best Option on Graphs, Using Bounded Local Memory},
  author = {Su, Lili and Zubeldia, Martin and Lynch, Nancy},
  journal = {Proceedings of the ACM on Measurement and Analysis of Computing Systems},
  volume = {3},
  number = {1},
  article = {11},
  year = {2019},
  publisher = {ACM}
}
```
