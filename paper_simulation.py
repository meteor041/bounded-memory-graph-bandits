"""Simulation code for Su, Zubeldia, and Lynch (2019).

This is an independent implementation of Algorithm 1 and the ODEs used for
Fig. 1 in "Collaboratively Learning the Best Option on Graphs, Using Bounded
Local Memory". It does not depend on external Python packages.
"""

from __future__ import annotations

import argparse
import csv
import html
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class Config:
    n: int
    lambda_rate: float
    mu: float
    reward_probs: tuple[float, ...]
    initial: tuple[float, ...]
    graph: str
    degree: int
    t_max: float
    dt: float
    trajectories: int
    seed: int
    output_dir: Path
    output_prefix: str
    write_svg: bool


def parse_float_tuple(value: str, *, label: str) -> tuple[float, ...]:
    try:
        parsed = tuple(float(part.strip()) for part in value.split(",") if part.strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"{label} must be comma-separated floats") from exc
    if not parsed:
        raise argparse.ArgumentTypeError(f"{label} cannot be empty")
    return parsed


def build_times(t_max: float, dt: float) -> list[float]:
    steps = int(math.floor(t_max / dt))
    times = [round(i * dt, 12) for i in range(steps + 1)]
    if not math.isclose(times[-1], t_max):
        times.append(t_max)
    return times


def complete_graph(n: int) -> list[list[int]]:
    return [[j for j in range(n) if j != i] for i in range(n)]


def cycle_graph(n: int) -> list[list[int]]:
    return [[(i - 1) % n, (i + 1) % n] for i in range(n)]


def ring_graph(n: int, degree: int) -> list[list[int]]:
    if degree <= 0 or degree >= n:
        raise ValueError("ring graph degree must be in [1, n - 1]")
    if degree % 2 != 0:
        raise ValueError("ring graph degree must be even")

    half = degree // 2
    adjacency: list[list[int]] = []
    for i in range(n):
        neighbors = []
        for offset in range(1, half + 1):
            neighbors.append((i - offset) % n)
            neighbors.append((i + offset) % n)
        adjacency.append(neighbors)
    return adjacency


def build_graph(config: Config) -> list[list[int]]:
    if config.n < 2:
        raise ValueError("n must be at least 2 because peer recommendation needs neighbors")
    if config.graph == "complete":
        return complete_graph(config.n)
    if config.graph == "cycle":
        return cycle_graph(config.n)
    if config.graph == "ring":
        return ring_graph(config.n, config.degree)
    raise ValueError(f"unknown graph type: {config.graph}")


def counts_from_fractions(fractions: tuple[float, ...], n: int) -> list[int]:
    raw = [fraction * n for fraction in fractions]
    counts = [int(math.floor(value)) for value in raw]
    remainder = n - sum(counts)
    order = sorted(range(len(fractions)), key=lambda idx: raw[idx] - counts[idx], reverse=True)
    for idx in order[:remainder]:
        counts[idx] += 1
    return counts


def initial_states(config: Config, rng: random.Random) -> tuple[list[int], list[int]]:
    counts = counts_from_fractions(config.initial, config.n)
    states: list[int] = []
    for memory_state, count in enumerate(counts):
        states.extend([memory_state] * count)
    rng.shuffle(states)
    return states, counts


def fractions(counts: Iterable[int], n: int) -> list[float]:
    return [count / n for count in counts]


def simulate_once(
    config: Config,
    adjacency: list[list[int]],
    times: list[float],
    rng: random.Random,
) -> list[list[float]]:
    states, counts = initial_states(config, rng)
    k_count = len(config.reward_probs)
    trajectory: list[list[float]] = [fractions(counts, config.n) for _ in times]

    t = 0.0
    sample_idx = 1
    total_clock_rate = config.n * config.lambda_rate

    while sample_idx < len(times):
        event_time = t + rng.expovariate(total_clock_rate)

        while sample_idx < len(times) and times[sample_idx] <= event_time:
            trajectory[sample_idx] = fractions(counts, config.n)
            sample_idx += 1

        if event_time > config.t_max:
            break

        t = event_time
        agent = rng.randrange(config.n)
        memory = states[agent]

        if memory == 0 and rng.random() < config.mu:
            choice = rng.randrange(1, k_count + 1)
        else:
            neighbor = adjacency[agent][rng.randrange(len(adjacency[agent]))]
            choice = states[neighbor]

        if choice > 0 and rng.random() < config.reward_probs[choice - 1]:
            if choice != memory:
                counts[memory] -= 1
                counts[choice] += 1
                states[agent] = choice

    while sample_idx < len(times):
        trajectory[sample_idx] = fractions(counts, config.n)
        sample_idx += 1

    return trajectory


def ode_rhs(
    y: list[float],
    reward_probs: tuple[float, ...],
    lambda_rate: float,
    mu: float,
) -> list[float]:
    y0 = y[0]
    arms = y[1:]
    weighted_reward = sum(p * yk for p, yk in zip(reward_probs, arms))
    mean_reward = sum(reward_probs) / len(reward_probs)

    dy0 = -y0 * lambda_rate * (mu * mean_reward + (1.0 - mu) * weighted_reward)
    derivatives = [dy0]

    for idx, p_k in enumerate(reward_probs):
        yk = arms[idx]
        pairwise_advantage = sum((p_k - p_j) * yj for p_j, yj in zip(reward_probs, arms))
        drift = (1.0 - mu) * p_k * y0 + pairwise_advantage
        derivatives.append(y0 * lambda_rate * mu * p_k / len(reward_probs) + yk * lambda_rate * drift)

    return derivatives


def rk4_step(
    y: list[float],
    h: float,
    reward_probs: tuple[float, ...],
    lambda_rate: float,
    mu: float,
) -> list[float]:
    k1 = ode_rhs(y, reward_probs, lambda_rate, mu)
    k2 = ode_rhs([value + 0.5 * h * delta for value, delta in zip(y, k1)], reward_probs, lambda_rate, mu)
    k3 = ode_rhs([value + 0.5 * h * delta for value, delta in zip(y, k2)], reward_probs, lambda_rate, mu)
    k4 = ode_rhs([value + h * delta for value, delta in zip(y, k3)], reward_probs, lambda_rate, mu)
    next_y = [
        value + (h / 6.0) * (d1 + 2.0 * d2 + 2.0 * d3 + d4)
        for value, d1, d2, d3, d4 in zip(y, k1, k2, k3, k4)
    ]
    return normalize_simplex(next_y)


def normalize_simplex(y: list[float]) -> list[float]:
    clipped = [min(1.0, max(0.0, value)) for value in y]
    total = sum(clipped)
    if total == 0.0:
        return clipped
    return [value / total for value in clipped]


def solve_ode(config: Config, times: list[float]) -> list[list[float]]:
    y = list(config.initial)
    solution = [y[:]]
    current_t = times[0]
    max_step = min(config.dt, 0.01)

    for target_t in times[1:]:
        while current_t < target_t:
            h = min(max_step, target_t - current_t)
            y = rk4_step(y, h, config.reward_probs, config.lambda_rate, config.mu)
            current_t += h
        solution.append(y[:])
    return solution


def write_csv(
    path: Path,
    times: list[float],
    ode: list[list[float]],
    simulations: list[list[list[float]]],
) -> None:
    state_count = len(ode[0])
    header = ["time"]
    header.extend(f"ode_y{idx}" for idx in range(state_count))
    for rep_idx in range(len(simulations)):
        header.extend(f"sim{rep_idx + 1}_y{idx}" for idx in range(state_count))

    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        for row_idx, time_value in enumerate(times):
            row = [f"{time_value:.12g}"]
            row.extend(f"{value:.12g}" for value in ode[row_idx])
            for simulation in simulations:
                row.extend(f"{value:.12g}" for value in simulation[row_idx])
            writer.writerow(row)


def svg_polyline(
    points: list[tuple[float, float]],
    *,
    stroke: str,
    width: float,
    opacity: float,
    dasharray: str | None = None,
) -> str:
    point_text = " ".join(f"{x:.2f},{y:.2f}" for x, y in points)
    dash = f' stroke-dasharray="{html.escape(dasharray)}"' if dasharray else ""
    return (
        f'<polyline points="{point_text}" fill="none" stroke="{stroke}" '
        f'stroke-width="{width}" stroke-opacity="{opacity}"{dash}/>'
    )


def write_svg(
    path: Path,
    times: list[float],
    ode: list[list[float]],
    simulations: list[list[list[float]]],
    title: str,
) -> None:
    width, height = 1040, 660
    left, right, top, bottom = 82, 30, 48, 86
    plot_w = width - left - right
    plot_h = height - top - bottom
    colors = ["#4b5563", "#2563eb", "#dc2626", "#059669", "#9333ea", "#ea580c"]
    state_count = len(ode[0])
    t0, t1 = times[0], times[-1]

    def project(time_value: float, y_value: float) -> tuple[float, float]:
        x = left + (time_value - t0) / (t1 - t0) * plot_w if t1 > t0 else left
        y = top + (1.0 - y_value) * plot_h
        return x, y

    lines: list[str] = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="{0}" height="{1}" viewBox="0 0 {0} {1}">'.format(
            width, height
        ),
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{left}" y="28" font-family="Arial, sans-serif" font-size="20" fill="#111827">{html.escape(title)}</text>',
    ]

    for tick in range(6):
        y_value = tick / 5
        _, y = project(t0, y_value)
        lines.append(f'<line x1="{left}" x2="{width - right}" y1="{y:.2f}" y2="{y:.2f}" stroke="#e5e7eb"/>')
        lines.append(
            f'<text x="{left - 12}" y="{y + 4:.2f}" text-anchor="end" font-family="Arial, sans-serif" '
            f'font-size="12" fill="#4b5563">{y_value:.1f}</text>'
        )

    x_tick_count = 5
    for tick in range(x_tick_count + 1):
        time_value = t0 + (t1 - t0) * tick / x_tick_count
        x, _ = project(time_value, 0)
        lines.append(f'<line x1="{x:.2f}" x2="{x:.2f}" y1="{top}" y2="{height - bottom}" stroke="#f3f4f6"/>')
        lines.append(
            f'<text x="{x:.2f}" y="{height - bottom + 26}" text-anchor="middle" font-family="Arial, sans-serif" '
            f'font-size="12" fill="#4b5563">{time_value:.0f}</text>'
        )

    lines.append(f'<line x1="{left}" x2="{left}" y1="{top}" y2="{height - bottom}" stroke="#111827"/>')
    lines.append(f'<line x1="{left}" x2="{width - right}" y1="{height - bottom}" y2="{height - bottom}" stroke="#111827"/>')
    lines.append(
        f'<text x="{left + plot_w / 2:.2f}" y="{height - 30}" text-anchor="middle" '
        'font-family="Arial, sans-serif" font-size="14" fill="#111827">time</text>'
    )
    lines.append(
        f'<text x="24" y="{top + plot_h / 2:.2f}" text-anchor="middle" transform="rotate(-90 24 {top + plot_h / 2:.2f})" '
        'font-family="Arial, sans-serif" font-size="14" fill="#111827">population fraction</text>'
    )

    for state_idx in range(state_count):
        color = colors[state_idx % len(colors)]
        ode_points = [project(time_value, row[state_idx]) for time_value, row in zip(times, ode)]
        lines.append(svg_polyline(ode_points, stroke=color, width=3.0, opacity=0.95, dasharray="8 5"))

        for simulation in simulations:
            sim_points = [project(time_value, row[state_idx]) for time_value, row in zip(times, simulation)]
            lines.append(svg_polyline(sim_points, stroke=color, width=1.6, opacity=0.35))

    legend_x = left
    legend_y = height - 52
    for state_idx in range(state_count):
        color = colors[state_idx % len(colors)]
        x = legend_x + state_idx * 145
        lines.append(f'<line x1="{x}" x2="{x + 28}" y1="{legend_y}" y2="{legend_y}" stroke="{color}" stroke-width="3"/>')
        lines.append(
            f'<text x="{x + 36}" y="{legend_y + 4}" font-family="Arial, sans-serif" font-size="13" '
            f'fill="#111827">y{state_idx}</text>'
        )
    lines.append(
        f'<text x="{width - right}" y="{legend_y + 4}" text-anchor="end" font-family="Arial, sans-serif" '
        'font-size="12" fill="#4b5563">dashed: ODE, solid: stochastic sample paths</text>'
    )
    lines.append("</svg>")

    path.write_text("\n".join(lines), encoding="utf-8")


def validate_config(config: Config) -> None:
    if config.lambda_rate <= 0:
        raise ValueError("lambda-rate must be positive")
    if not 0.0 <= config.mu <= 1.0:
        raise ValueError("mu must be in [0, 1]")
    if any(prob < 0.0 or prob > 1.0 for prob in config.reward_probs):
        raise ValueError("reward probabilities must be in [0, 1]")
    if len(config.initial) != len(config.reward_probs) + 1:
        raise ValueError("initial must have K + 1 entries: y0,y1,...,yK")
    if any(value < 0.0 for value in config.initial):
        raise ValueError("initial fractions must be non-negative")
    if not math.isclose(sum(config.initial), 1.0, rel_tol=1e-9, abs_tol=1e-9):
        raise ValueError("initial fractions must sum to 1")
    if config.t_max <= 0:
        raise ValueError("t-max must be positive")
    if config.dt <= 0:
        raise ValueError("dt must be positive")
    if config.trajectories <= 0:
        raise ValueError("trajectories must be positive")


def parse_args() -> Config:
    parser = argparse.ArgumentParser(
        description="Reproduce the bounded-local-memory graph learning simulation from Su et al. (2019)."
    )
    parser.add_argument("--n", type=int, default=200, help="number of agents")
    parser.add_argument("--lambda-rate", type=float, default=1.0, help="Poisson clock rate per agent")
    parser.add_argument("--mu", type=float, default=0.2, help="uniform sampling probability for undecided agents")
    parser.add_argument("--reward-probs", default="0.8,0.4", help="comma-separated Bernoulli success probabilities")
    parser.add_argument("--initial", default=None, help="comma-separated initial fractions y0,y1,...,yK")
    parser.add_argument("--graph", choices=["complete", "cycle", "ring"], default="complete", help="communication graph")
    parser.add_argument("--degree", type=int, default=20, help="degree used by --graph ring")
    parser.add_argument("--t-max", type=float, default=20.0, help="simulation horizon")
    parser.add_argument("--dt", type=float, default=0.05, help="output sampling interval")
    parser.add_argument("--trajectories", type=int, default=5, help="number of stochastic sample paths")
    parser.add_argument("--seed", type=int, default=7, help="random seed")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"), help="directory for CSV/SVG outputs")
    parser.add_argument("--output-prefix", default="figure1", help="output file prefix")
    parser.add_argument("--no-svg", action="store_true", help="skip SVG plot output")
    args = parser.parse_args()

    reward_probs = parse_float_tuple(args.reward_probs, label="reward-probs")
    if args.initial is None:
        initial = tuple([1.0] + [0.0] * len(reward_probs))
    else:
        initial = parse_float_tuple(args.initial, label="initial")

    config = Config(
        n=args.n,
        lambda_rate=args.lambda_rate,
        mu=args.mu,
        reward_probs=reward_probs,
        initial=initial,
        graph=args.graph,
        degree=args.degree,
        t_max=args.t_max,
        dt=args.dt,
        trajectories=args.trajectories,
        seed=args.seed,
        output_dir=args.output_dir,
        output_prefix=args.output_prefix,
        write_svg=not args.no_svg,
    )
    validate_config(config)
    return config


def main() -> None:
    config = parse_args()
    config.output_dir.mkdir(parents=True, exist_ok=True)

    times = build_times(config.t_max, config.dt)
    adjacency = build_graph(config)
    ode = solve_ode(config, times)

    simulations = []
    for rep_idx in range(config.trajectories):
        rng = random.Random(config.seed + rep_idx)
        simulations.append(simulate_once(config, adjacency, times, rng))

    csv_path = config.output_dir / f"{config.output_prefix}.csv"
    write_csv(csv_path, times, ode, simulations)

    written = [csv_path]
    if config.write_svg:
        svg_path = config.output_dir / f"{config.output_prefix}.svg"
        title = (
            f"N={config.n}, lambda={config.lambda_rate:g}, mu={config.mu:g}, "
            f"p={list(config.reward_probs)}, graph={config.graph}"
        )
        write_svg(svg_path, times, ode, simulations, title)
        written.append(svg_path)

    print("Wrote:")
    for path in written:
        print(f"  {path}")


if __name__ == "__main__":
    main()
