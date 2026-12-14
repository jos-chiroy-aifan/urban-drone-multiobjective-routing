"""Geometric visibility heuristic combining polar sweep, weighted insertion, and 2-opt."""

import math
from common.graph import INF, UrbanGraph, evaluate_tour
from common.pareto import ParetoArchive, Solution


def _polar_angle_order(graph: UrbanGraph, start_offset: float = 0.0) -> list[int]:
    """Order destinations by polar angle relative to the central hub."""
    hx, hy = graph.coords[graph.hub_id]
    dests = graph.destination_ids
    return sorted(
        dests,
        key=lambda v: (
            math.atan2(graph.coords[v][1] - hy, graph.coords[v][0] - hx) + start_offset
        )
        % (2.0 * math.pi),
    )


def _weighted_nearest_visibility(
    graph: UrbanGraph, w_dist: float, w_risk: float, start_node: int
) -> list[int]:
    """Construct a visibility-feasible tour using scalarized distance-risk nearest neighbor."""
    unvisited = set(graph.destination_ids)
    order = [start_node]
    unvisited.remove(start_node)
    curr = start_node

    while unvisited:
        best_v = None
        best_cost = INF
        for v in unvisited:
            if graph.feasible[curr][v]:
                cost = w_dist * graph.dist[curr][v] + w_risk * graph.risk[curr][v]
            else:
                relay = graph.charger_relay[curr][v]
                if relay:
                    legs = [curr] + list(relay) + [v]
                    d_sum = sum(graph.dist[legs[k]][legs[k + 1]] for k in range(len(legs) - 1))
                    r_sum = sum(graph.risk[legs[k]][legs[k + 1]] for k in range(len(legs) - 1))
                    cost = w_dist * d_sum + w_risk * r_sum + 12.0 * len(relay)
                else:
                    cost = INF
            if cost < best_cost:
                best_cost = cost
                best_v = v

        if best_v is None:
            best_v = min(unvisited)
        order.append(best_v)
        unvisited.remove(best_v)
        curr = best_v

    return order


def _geometric_2opt(
    order: list[int],
    graph: UrbanGraph,
    w_dist: float,
    w_risk: float,
    w_recharges: float,
    proactive_ratio: float,
    archive: ParetoArchive,
) -> None:
    """Apply geometric 2-opt segment reversals and insert non-dominated tours into archive."""
    best_order = list(order)
    eval_res = evaluate_tour(best_order, graph, proactive_ratio)
    if eval_res is None:
        return

    best_sol = Solution(eval_res[0], eval_res[1], eval_res[2], tuple(eval_res[3]))
    archive.add(best_sol)
    best_score = (
        w_dist * best_sol.distance
        + w_risk * best_sol.risk
        + w_recharges * best_sol.recharges
    )
    n = len(best_order)
    improved = True

    while improved:
        improved = False
        for i in range(n - 1):
            for j in range(i + 1, n):
                cand_order = best_order[:i] + best_order[i : j + 1][::-1] + best_order[j + 1 :]
                cand_eval = evaluate_tour(cand_order, graph, proactive_ratio)
                if cand_eval is None:
                    continue
                cand_sol = Solution(
                    cand_eval[0], cand_eval[1], cand_eval[2], tuple(cand_eval[3])
                )
                archive.add(cand_sol)
                cand_score = (
                    w_dist * cand_sol.distance
                    + w_risk * cand_sol.risk
                    + w_recharges * cand_sol.recharges
                )
                if cand_score + 1e-6 < best_score:
                    best_order = cand_order
                    best_score = cand_score
                    improved = True


def solve_geo_heuristic(graph: UrbanGraph) -> list[Solution]:
    """Generate a Pareto front approximation using visibility-graph construction and 2-opt."""
    archive = ParetoArchive()
    configs = [
        (1.0, 0.0, 40.0, 0.0),
        (0.85, 0.15, 25.0, 0.0),
        (0.65, 0.35, 15.0, 0.25),
        (0.50, 0.50, 5.0, 0.40),
        (0.30, 0.70, 0.0, 0.45),
        (0.10, 0.90, 0.0, 0.55),
        (0.0, 1.0, 0.0, 0.60),
    ]

    seeds: list[tuple[list[int], float, float, float, float]] = []
    for k in range(3):
        angle_order = _polar_angle_order(graph, start_offset=k * (2.0 * math.pi / 3.0))
        wd, wr, wc, ratio = configs[k * 2]
        seeds.append((angle_order, wd, wr, wc, ratio))

    dests = graph.destination_ids
    for idx, (wd, wr, wc, ratio) in enumerate(configs):
        start_v = dests[idx % len(dests)]
        nn_order = _weighted_nearest_visibility(graph, wd, wr, start_v)
        seeds.append((nn_order, wd, wr, wc, ratio))

    for base_order, wd, wr, wc, ratio in seeds:
        _geometric_2opt(base_order, graph, wd, wr, wc, ratio, archive)

    return archive.solutions