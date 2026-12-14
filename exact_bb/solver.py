"""Multi-objective Branch-and-Bound with admissible lower bounds and Pareto dominance pruning."""

import math
import time
from common.graph import INF, UrbanGraph, min_safety_reserve
from common.pareto import ParetoArchive, Solution, dominates


def solve_exact_bb(
    graph: UrbanGraph, time_limit_sec: float = 2.0
) -> tuple[list[Solution], bool]:
    """Explore Hamiltonian tours via Branch-and-Bound with Pareto and state dominance pruning.

    Returns (pareto_solutions, completed_within_budget).
    """
    n = graph.num_destinations
    full_mask = (1 << n) - 1
    archive = ParetoArchive()
    start_time = time.perf_counter()
    completed = True

    # Admissible minimum outgoing arc weights across ALL vertices (including chargers)
    min_out_d = [INF] * graph.total_vertices
    min_out_r = [INF] * graph.total_vertices
    min_out_b = [INF] * graph.total_vertices
    for u in range(n + 1):
        for v in range(graph.total_vertices):
            if u != v and graph.feasible[u][v]:
                if graph.dist[u][v] < min_out_d[u]:
                    min_out_d[u] = graph.dist[u][v]
                if graph.risk[u][v] < min_out_r[u]:
                    min_out_r[u] = graph.risk[u][v]
                if graph.battery[u][v] < min_out_b[u]:
                    min_out_b[u] = graph.battery[u][v]
        if min_out_d[u] == INF:
            min_out_d[u] = 0.0
            min_out_r[u] = 0.0
            min_out_b[u] = 0.0

    # State dominance table: (node, visited_mask) -> list of (dist, risk, recharges, rem_bat)
    state_front: dict[tuple[int, int], list[tuple[float, float, int, float]]] = {}

    def _is_state_dominated(
        node: int, mask: int, d: float, r: float, c: int, bat: float
    ) -> bool:
        key = (node, mask)
        entries = state_front.get(key)
        if entries:
            for ed, er, ec, ebat in entries:
                if ed <= d + 1e-7 and er <= r + 1e-7 and ec <= c and ebat >= bat - 1e-7:
                    return True
            state_front[key] = [
                e
                for e in entries
                if not (d <= e[0] + 1e-7 and r <= e[1] + 1e-7 and c <= e[2] and bat >= e[3] - 1e-7)
            ]
            state_front[key].append((d, r, c, bat))
        else:
            state_front[key] = [(d, r, c, bat)]
        return False

    def _lower_bound(
        node: int, mask: int, d: float, r: float, c: int, bat: float
    ) -> tuple[float, float, int]:
        rem_d = min_out_d[node]
        rem_r = min_out_r[node]
        rem_b = min_out_b[node]
        for dest_idx in range(n):
            if not (mask & (1 << dest_idx)):
                v = dest_idx + 1
                rem_d += min_out_d[v]
                rem_r += min_out_r[v]
                rem_b += min_out_b[v]
        extra_recharges = max(0, math.ceil((rem_b - bat - 1e-9) / graph.battery_capacity))
        return (d + rem_d, r + rem_r, c + extra_recharges)

    stack: list[tuple[int, int, float, float, int, float, tuple[int, ...]]] = [
        (graph.hub_id, 0, 0.0, 0.0, 0, graph.battery_capacity, (graph.hub_id,))
    ]

    nodes_visited = 0
    while stack:
        nodes_visited += 1
        if (nodes_visited & 255) == 0 and (time.perf_counter() - start_time) > time_limit_sec:
            completed = False
            break

        curr, mask, d_acc, r_acc, c_acc, bat_rem, path = stack.pop()

        if mask == full_mask:
            hub = graph.hub_id
            if graph.feasible[curr][hub] and bat_rem >= graph.battery[curr][hub]:
                archive.add(
                    Solution(
                        distance=d_acc + graph.dist[curr][hub],
                        risk=r_acc + graph.risk[curr][hub],
                        recharges=c_acc,
                        route=path + (hub,),
                    )
                )
            else:
                relay = graph.charger_relay[curr][hub]
                if relay:
                    td, tr, tc, tb, prev_n, valid = d_acc, r_acc, c_acc, bat_rem, curr, True
                    for leg_idx, target in enumerate(list(relay) + [hub]):
                        if not graph.feasible[prev_n][target] or tb < graph.battery[prev_n][target]:
                            valid = False
                            break
                        td += graph.dist[prev_n][target]
                        tr += graph.risk[prev_n][target]
                        if leg_idx < len(relay):
                            tb = graph.battery_capacity
                            tc += 1
                        else:
                            tb -= graph.battery[prev_n][target]
                        prev_n = target
                    if valid:
                        archive.add(Solution(td, tr, tc, path + relay + (hub,)))
            continue

        lb = _lower_bound(curr, mask, d_acc, r_acc, c_acc, bat_rem)
        if any(dominates(sol.objectives, lb) for sol in archive.solutions):
            continue

        if _is_state_dominated(curr, mask, d_acc, r_acc, c_acc, bat_rem):
            continue

        transitions = []
        for dest_idx in range(n):
            if mask & (1 << dest_idx):
                continue
            nxt = dest_idx + 1
            nxt_mask = mask | (1 << dest_idx)
            reserve = min_safety_reserve(graph, nxt)

            if graph.feasible[curr][nxt] and bat_rem - graph.battery[curr][nxt] >= reserve:
                nd = d_acc + graph.dist[curr][nxt]
                nr = r_acc + graph.risk[curr][nxt]
                nb = bat_rem - graph.battery[curr][nxt]
                score = graph.dist[curr][nxt] + graph.risk[curr][nxt]
                transitions.append((score, nxt, nxt_mask, nd, nr, c_acc, nb, path + (nxt,)))

            relay = graph.charger_relay[curr][nxt]
            if relay and (not graph.feasible[curr][nxt] or bat_rem < 0.65 * graph.battery_capacity):
                td, tr, tc, tb, prev_n, valid = d_acc, r_acc, c_acc, bat_rem, curr, True
                for leg_idx, target in enumerate(list(relay) + [nxt]):
                    if not graph.feasible[prev_n][target] or tb < graph.battery[prev_n][target]:
                        valid = False
                        break
                    td += graph.dist[prev_n][target]
                    tr += graph.risk[prev_n][target]
                    if leg_idx < len(relay):
                        tb = graph.battery_capacity
                        tc += 1
                    else:
                        tb -= graph.battery[prev_n][target]
                    prev_n = target
                if valid and tb >= reserve:
                    score = (td - d_acc) + (tr - r_acc) + 20.0 * (tc - c_acc)
                    transitions.append((score, nxt, nxt_mask, td, tr, tc, tb, path + relay + (nxt,)))

        transitions.sort(key=lambda t: t[0], reverse=True)
        for _, nxt, nxt_mask, nd, nr, nc, nb, npath in transitions:
            stack.append((nxt, nxt_mask, nd, nr, nc, nb, npath))

    return archive.solutions, completed