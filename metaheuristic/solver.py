"""Multi-Objective Simulated Annealing (MOSA) with Pareto archive and neighborhood operators."""

import math
import random
from common.graph import UrbanGraph, evaluate_tour
from common.pareto import ParetoArchive, Solution, dominates


def _initial_feasible_order(graph: UrbanGraph, rng: random.Random) -> list[int]:
    """Build a randomized visibility-biased tour as starting state for Simulated Annealing."""
    unvisited = set(graph.destination_ids)
    curr = graph.hub_id
    order: list[int] = []

    while unvisited:
        feasible_next = [v for v in unvisited if graph.feasible[curr][v]]
        pool = feasible_next if feasible_next else list(unvisited)
        pool.sort(key=lambda v: graph.dist[curr][v] + graph.risk[curr][v])
        top_k = pool[: min(3, len(pool))]
        nxt = rng.choice(top_k)
        order.append(nxt)
        unvisited.remove(nxt)
        curr = nxt

    return order


def _perturb_order(order: list[int], rng: random.Random) -> list[int]:
    """Apply 2-opt reversal, node swap, or relocate move to a destination permutation."""
    n = len(order)
    cand = list(order)
    if n < 2:
        return cand

    op = rng.random()
    if op < 0.45:
        i, j = sorted(rng.sample(range(n), 2))
        cand[i : j + 1] = reversed(cand[i : j + 1])
    elif op < 0.80:
        i, j = rng.sample(range(n), 2)
        cand[i], cand[j] = cand[j], cand[i]
    else:
        i, j = rng.sample(range(n), 2)
        node = cand.pop(i)
        cand.insert(j, node)
    return cand


def solve_metaheuristic(
    graph: UrbanGraph,
    seed: int = 42,
    iterations: int = 900,
    t_start: float = 35.0,
    t_end: float = 0.25,
) -> list[Solution]:
    """Refine urban drone tours via Multi-Objective Simulated Annealing (MOSA)."""
    rng = random.Random(seed)
    archive = ParetoArchive()
    ratios = (0.0, 0.25, 0.45, 0.60)

    curr_order = _initial_feasible_order(graph, rng)
    curr_ratio = 0.0
    curr_eval = evaluate_tour(curr_order, graph, curr_ratio)

    for attempt in range(40):
        if curr_eval is not None:
            break
        curr_order = _initial_feasible_order(graph, rng) if attempt < 20 else list(graph.destination_ids)
        if attempt >= 20:
            rng.shuffle(curr_order)
        curr_ratio = ratios[attempt % len(ratios)]
        curr_eval = evaluate_tour(curr_order, graph, curr_ratio)

    if curr_eval is None:
        return []

    curr_sol = Solution(curr_eval[0], curr_eval[1], curr_eval[2], tuple(curr_eval[3]))
    archive.add(curr_sol)

    alpha = (t_end / t_start) ** (1.0 / max(iterations, 1))
    temp = t_start

    for step in range(iterations):
        # Cycle scalarization weights across distance, risk, and recharge count
        phase = (step % 120) / 120.0
        w_dist = 0.10 + 0.80 * phase
        w_risk = 1.0 - w_dist
        w_recharges = 35.0 * (1.0 - phase)

        cand_order = _perturb_order(curr_order, rng)
        cand_ratio = rng.choice(ratios) if rng.random() < 0.25 else curr_ratio
        cand_eval = evaluate_tour(cand_order, graph, cand_ratio)

        if cand_eval is not None:
            cand_sol = Solution(
                cand_eval[0], cand_eval[1], cand_eval[2], tuple(cand_eval[3])
            )
            archive.add(cand_sol)

            curr_energy = (
                w_dist * curr_sol.distance
                + w_risk * curr_sol.risk
                + w_recharges * curr_sol.recharges
            )
            cand_energy = (
                w_dist * cand_sol.distance
                + w_risk * cand_sol.risk
                + w_recharges * cand_sol.recharges
            )
            delta = cand_energy - curr_energy

            if dominates(cand_sol.objectives, curr_sol.objectives) or delta <= 0.0:
                curr_order, curr_ratio, curr_sol = cand_order, cand_ratio, cand_sol
            elif rng.random() < math.exp(-delta / max(temp, 1e-9)):
                curr_order, curr_ratio, curr_sol = cand_order, cand_ratio, cand_sol

        temp *= alpha

    return archive.solutions