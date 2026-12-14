"""Experimental benchmark runner: isolated CPU timing (5 replicas), peak memory, CSV, and charts."""

import argparse
import csv
import json
import time
import tracemalloc
from pathlib import Path
from typing import Callable

import matplotlib.pyplot as plt

from common.graph import UrbanGraph, load_instance
from common.pareto import Solution, compute_diversity, compute_hypervolume
from exact_bb.solver import solve_exact_bb
from generate_instances import INSTANCE_SIZES, generate_all_instances
from geo_heuristic.solver import solve_geo_heuristic
from metaheuristic.solver import solve_metaheuristic

REPLICAS = 5
EXACT_TIME_LIMIT_SEC = 2.0


def _measure_cpu_replicas(
    runner: Callable[[int], list[Solution]], replicas: int = REPLICAS
) -> tuple[float, float, list[Solution]]:
    """Measure mean and std CPU time across replicas with tracemalloc disabled."""
    times_ms: list[float] = []
    last_front: list[Solution] = []

    for rep in range(replicas):
        t0 = time.perf_counter()
        last_front = runner(rep)
        t1 = time.perf_counter()
        times_ms.append((t1 - t0) * 1000.0)

    mean_ms = sum(times_ms) / len(times_ms)
    variance = sum((t - mean_ms) ** 2 for t in times_ms) / len(times_ms)
    return mean_ms, variance**0.5, last_front


def _measure_peak_memory_kb(runner: Callable[[int], list[Solution]]) -> float:
    """Measure peak dynamic memory in KB on an isolated run."""
    tracemalloc.start()
    runner(0)
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return peak_bytes / 1024.0


def evaluate_instance(graph: UrbanGraph) -> list[dict[str, str | int | float]]:
    """Evaluate exact_bb, geo_heuristic, and metaheuristic on a single UrbanGraph instance."""
    bb_completed_flag = True

    def run_bb(_: int) -> list[Solution]:
        nonlocal bb_completed_flag
        sols, comp = solve_exact_bb(graph, time_limit_sec=EXACT_TIME_LIMIT_SEC)
        bb_completed_flag = comp
        return sols

    def run_geo(_: int) -> list[Solution]:
        return solve_geo_heuristic(graph)

    def run_meta(rep: int) -> list[Solution]:
        return solve_metaheuristic(graph, seed=100 + rep * 31, iterations=900)

    algorithms = [
        ("exact_bb", run_bb),
        ("geo_heuristic", run_geo),
        ("metaheuristic", run_meta),
    ]

    raw_results: dict[str, tuple[float, float, float, list[Solution]]] = {}
    all_solutions: list[Solution] = []

    for alg_name, fn in algorithms:
        mean_ms, std_ms, front = _measure_cpu_replicas(fn, REPLICAS)
        peak_kb = _measure_peak_memory_kb(fn)
        raw_results[alg_name] = (mean_ms, std_ms, peak_kb, front)
        all_solutions.extend(front)

    # Establish shared normalization bounds and reference point across all solvers on this instance
    min_d = min(s.distance for s in all_solutions)
    max_d = max(s.distance for s in all_solutions)
    min_r = min(s.risk for s in all_solutions)
    max_r = max(s.risk for s in all_solutions)
    min_c = float(min(s.recharges for s in all_solutions))
    max_c = float(max(s.recharges for s in all_solutions))

    ref_point = (max_d * 1.15 + 10.0, max_r * 1.15 + 10.0, int(max_c) + 2)
    min_bounds = (min_d, min_r, min_c)
    max_bounds = (max_d, max_r, max_c)

    rows: list[dict[str, str | int | float]] = []
    for alg_name, (mean_ms, std_ms, peak_kb, front) in raw_results.items():
        hv = compute_hypervolume(front, ref_point)
        div = compute_diversity(front, min_bounds, max_bounds)
        best_d = min(s.distance for s in front) if front else 0.0
        best_r = min(s.risk for s in front) if front else 0.0
        min_rech = min(s.recharges for s in front) if front else 0

        status = "complete" if (alg_name != "exact_bb" or bb_completed_flag) else "timeout_bound"
        rows.append(
            {
                "N": graph.num_destinations,
                "algorithm": alg_name,
                "status": status,
                "mean_time_ms": round(mean_ms, 3),
                "std_time_ms": round(std_ms, 3),
                "peak_mem_kb": round(peak_kb, 2),
                "pareto_size": len(front),
                "hypervolume": round(hv, 2),
                "diversity": round(div, 4),
                "min_dist": round(best_d, 2),
                "min_risk": round(best_r, 2),
                "min_recharges": min_rech,
            }
        )
    return rows


def generate_charts(rows: list[dict[str, str | int | float]], results_dir: Path) -> None:
    """Generate the three required comparison plots from benchmark summary rows."""
    algs = ["exact_bb", "geo_heuristic", "metaheuristic"]
    labels = {
        "exact_bb": "Exact Branch & Bound",
        "geo_heuristic": "Geometric Visibility Heuristic",
        "metaheuristic": "Multi-Objective Simulated Annealing",
    }
    markers = {"exact_bb": "o", "geo_heuristic": "s", "metaheuristic": "^"}

    # 1. Time vs. N (log-scale)
    fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=300)
    for alg in algs:
        sub = [r for r in rows if r["algorithm"] == alg]
        ns = [int(r["N"]) for r in sub]
        ts = [float(r["mean_time_ms"]) for r in sub]
        ax.plot(ns, ts, marker=markers[alg], linewidth=2, label=labels[alg])
    ax.set_yscale("log")
    ax.set_xticks(INSTANCE_SIZES)
    ax.set_title("Execution Time vs. Number of Destinations (Log Scale)")
    ax.set_xlabel("Number of Destinations (N)")
    ax.set_ylabel("Mean Execution Time (ms, log scale)")
    ax.grid(True, which="both", linestyle="--", alpha=0.45)
    ax.legend()
    plt.tight_layout()
    plt.savefig(results_dir / "time_vs_n.png")
    plt.close(fig)

    # 2. Hypervolume dominated by each technique
    fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=300)
    for alg in algs:
        sub = [r for r in rows if r["algorithm"] == alg]
        ns = [int(r["N"]) for r in sub]
        hvs = [float(r["hypervolume"]) for r in sub]
        ax.plot(ns, hvs, marker=markers[alg], linewidth=2, label=labels[alg])
    ax.set_xticks(INSTANCE_SIZES)
    ax.set_title("Dominated 3D Hypervolume vs. Instance Size")
    ax.set_xlabel("Number of Destinations (N)")
    ax.set_ylabel("Dominated Hypervolume")
    ax.grid(True, linestyle="--", alpha=0.45)
    ax.legend()
    plt.tight_layout()
    plt.savefig(results_dir / "hypervolume_comparison.png")
    plt.close(fig)

    # 3. Diversity of the Pareto front
    fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=300)
    for alg in algs:
        sub = [r for r in rows if r["algorithm"] == alg]
        ns = [int(r["N"]) for r in sub]
        divs = [float(r["diversity"]) for r in sub]
        ax.plot(ns, divs, marker=markers[alg], linewidth=2, label=labels[alg])
    ax.set_xticks(INSTANCE_SIZES)
    ax.set_title("Pareto Front Diversity (Mean Consecutive Distance)")
    ax.set_xlabel("Number of Destinations (N)")
    ax.set_ylabel("Normalized Mean Distance")
    ax.grid(True, linestyle="--", alpha=0.45)
    ax.legend()
    plt.tight_layout()
    plt.savefig(results_dir / "diversity_comparison.png")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run urban drone multi-objective routing benchmark.")
    parser.add_argument(
        "--instance",
        type=str,
        default=None,
        help="Optional path to a single .json instance file.",
    )
    args = parser.parse_args()

    results_dir = Path("results")
    results_dir.mkdir(parents=True, exist_ok=True)

    if args.instance:
        instance_paths = [Path(args.instance)]
    else:
        instance_paths = [Path("instances") / f"instance_n{n}.json" for n in INSTANCE_SIZES]
        if not all(p.exists() for p in instance_paths):
            instance_paths = generate_all_instances()

    all_rows: list[dict[str, str | int | float]] = []
    header = (
        f"{'N':>3} | {'Algorithm':<14} | {'Status':<13} | {'Time(ms)':>9} | "
        f"{'Mem(KB)':>9} | {'|P|':>3} | {'Hypervol':>11} | {'Diversity':>9}"
    )
    print(header)
    print("-" * len(header))

    for path in instance_paths:
        graph = load_instance(path)
        rows = evaluate_instance(graph)
        all_rows.extend(rows)
        for r in rows:
            print(
                f"{r['N']:>3} | {r['algorithm']:<14} | {r['status']:<13} | "
                f"{r['mean_time_ms']:>9.3f} | {r['peak_mem_kb']:>9.2f} | "
                f"{r['pareto_size']:>3} | {r['hypervolume']:>11.2f} | {r['diversity']:>9.4f}"
            )

    csv_path = results_dir / "benchmark_results.csv"
    with csv_path.open(mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)

    if len(instance_paths) > 1:
        generate_charts(all_rows, results_dir)
        print(f"\nSaved CSV to {csv_path} and 3 PNG charts in {results_dir}/")
    else:
        print(f"\nSaved single-instance CSV to {csv_path}")


if __name__ == "__main__":
    main()