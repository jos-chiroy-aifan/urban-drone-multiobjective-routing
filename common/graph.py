"""Directed multi-weighted urban graph representation and battery-aware tour evaluation."""

import heapq
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from common.geometry import Point, Polygon, segment_intersects_polygon

INF = float("inf")


@dataclass(slots=True)
class UrbanGraph:
    """Directed weighted graph modeling hub, destinations, chargers, and no-fly zones."""

    name: str
    num_destinations: int
    battery_capacity: float
    coords: list[Point]
    charger_ids: list[int]
    no_fly_polygons: list[list[Point]]
    dist: list[list[float]]
    risk: list[list[float]]
    battery: list[list[float]]
    feasible: list[list[bool]]
    best_charger_between: list[list[int | None]]
    charger_relay: list[list[tuple[int, ...]]]

    @property
    def total_vertices(self) -> int:
        return len(self.coords)

    @property
    def hub_id(self) -> int:
        return 0

    @property
    def destination_ids(self) -> list[int]:
        return list(range(1, self.num_destinations + 1))


def _min_dist_to_polygons(p: Point, q: Point, polygons: Sequence[Polygon]) -> float:
    """Approximate minimum clearance from segment midpoint to polygon vertices."""
    mid = ((p[0] + q[0]) * 0.5, (p[1] + q[1]) * 0.5)
    best = INF
    for poly in polygons:
        for vx, vy in poly:
            d = math.hypot(mid[0] - vx, mid[1] - vy)
            if d < best:
                best = d
    return best


def _compute_charger_relay(
    u: int,
    v: int,
    charger_ids: list[int],
    dist: list[list[float]],
    risk: list[list[float]],
    battery: list[list[float]],
    feasible: list[list[bool]],
    battery_capacity: float,
) -> tuple[int, ...]:
    """Find minimum-cost sequence of intermediate chargers connecting u to v."""
    pq: list[tuple[float, int, tuple[int, ...]]] = []
    best_cost: dict[int, float] = {}

    for c in charger_ids:
        if feasible[u][c] and battery[u][c] <= battery_capacity:
            cost = dist[u][c] + 0.4 * risk[u][c]
            best_cost[c] = cost
            heapq.heappush(pq, (cost, c, (c,)))

    while pq:
        curr_cost, curr_c, path = heapq.heappop(pq)
        if curr_cost > best_cost.get(curr_c, INF):
            continue
        if feasible[curr_c][v] and battery[curr_c][v] <= battery_capacity:
            return path
        for nxt_c in charger_ids:
            if nxt_c in path:
                continue
            if feasible[curr_c][nxt_c] and battery[curr_c][nxt_c] <= battery_capacity:
                new_cost = curr_cost + dist[curr_c][nxt_c] + 0.4 * risk[curr_c][nxt_c]
                if new_cost < best_cost.get(nxt_c, INF):
                    best_cost[nxt_c] = new_cost
                    heapq.heappush(pq, (new_cost, nxt_c, path + (nxt_c,)))

    return ()


def load_instance(json_path: str | Path) -> UrbanGraph:
    """Load a JSON urban map instance and construct its directed multi-weight visibility graph."""
    data = json.loads(Path(json_path).read_text(encoding="utf-8"))
    hub: Point = tuple(data["hub"])
    destinations: list[Point] = [tuple(pt) for pt in data["destinations"]]
    chargers: list[Point] = [tuple(pt) for pt in data["chargers"]]
    polygons: list[list[Point]] = [
        [tuple(pt) for pt in poly] for poly in data["no_fly_polygons"]
    ]
    battery_cap = float(data["battery_capacity"])
    wind_x, wind_y = data.get("wind", [0.0, 0.0])

    coords: list[Point] = [hub] + destinations + chargers
    n_dest = len(destinations)
    charger_ids = list(range(n_dest + 1, len(coords)))
    total_v = len(coords)

    dist = [[INF] * total_v for _ in range(total_v)]
    risk = [[INF] * total_v for _ in range(total_v)]
    battery = [[INF] * total_v for _ in range(total_v)]
    feasible = [[False] * total_v for _ in range(total_v)]

    for u in range(total_v):
        dist[u][u] = 0.0
        risk[u][u] = 0.0
        battery[u][u] = 0.0
        for v in range(total_v):
            if u == v:
                continue
            pu, pv = coords[u], coords[v]
            if any(segment_intersects_polygon(pu, pv, poly) for poly in polygons):
                continue

            d = math.hypot(pv[0] - pu[0], pv[1] - pu[1])
            dx, dy = (pv[0] - pu[0]) / (d + 1e-12), (pv[1] - pu[1]) / (d + 1e-12)
            headwind = -(dx * wind_x + dy * wind_y)

            clearance = _min_dist_to_polygons(pu, pv, polygons)
            zone_penalty = 1.0 + 18.0 / (clearance + 4.0)
            dir_risk = 1.15 if (pv[0] + pv[1]) > (pu[0] + pu[1]) else 0.90

            feasible[u][v] = True
            dist[u][v] = d
            risk[u][v] = d * zone_penalty * dir_risk
            battery[u][v] = max(0.1 * d, d * (1.0 + 0.25 * headwind))

    best_charger: list[list[int | None]] = [[None] * total_v for _ in range(total_v)]
    charger_relay: list[list[tuple[int, ...]]] = [[() for _ in range(total_v)] for _ in range(total_v)]

    for u in range(total_v):
        for v in range(total_v):
            if u == v:
                continue
            best_c = None
            best_score = INF
            for c in charger_ids:
                if feasible[u][c] and feasible[c][v]:
                    score = dist[u][c] + dist[c][v] + 0.5 * (risk[u][c] + risk[c][v])
                    if score < best_score:
                        best_score = score
                        best_c = c
            best_charger[u][v] = best_c
            if best_c is not None:
                charger_relay[u][v] = (best_c,)
            else:
                charger_relay[u][v] = _compute_charger_relay(
                    u, v, charger_ids, dist, risk, battery, feasible, battery_cap
                )

    return UrbanGraph(
        name=data.get("name", Path(json_path).stem),
        num_destinations=n_dest,
        battery_capacity=battery_cap,
        coords=coords,
        charger_ids=charger_ids,
        no_fly_polygons=polygons,
        dist=dist,
        risk=risk,
        battery=battery,
        feasible=feasible,
        best_charger_between=best_charger,
        charger_relay=charger_relay,
    )


def min_safety_reserve(graph: UrbanGraph, node: int) -> float:
    """Return minimum battery required from node to reach any charger or the hub."""
    if node == graph.hub_id:
        return 0.0
    candidates = [graph.battery[node][graph.hub_id]] + [
        graph.battery[node][c] for c in graph.charger_ids
    ]
    valid = [b for b in candidates if b < INF]
    return min(valid) if valid else 0.0


def evaluate_tour(
    order: Sequence[int], graph: UrbanGraph, proactive_ratio: float = 0.0
) -> tuple[float, float, int, list[int]] | None:
    """Simulate a Hamiltonian destination sequence with battery constraints and charger relays."""
    if not order:
        return 0.0, 0.0, 0, [graph.hub_id]

    curr = graph.hub_id
    rem_bat = graph.battery_capacity
    tot_dist = 0.0
    tot_risk = 0.0
    recharges = 0
    route = [curr]

    stops = list(order) + [graph.hub_id]
    for idx, nxt in enumerate(stops):
        is_final_hub = idx == len(stops) - 1
        reserve = 0.0 if is_final_hub else min_safety_reserve(graph, nxt)
        threshold = proactive_ratio * graph.battery_capacity

        must_recharge = (
            not graph.feasible[curr][nxt]
            or rem_bat - graph.battery[curr][nxt] < reserve
            or (rem_bat < threshold and curr not in graph.charger_ids and curr != graph.hub_id)
        )

        if not must_recharge:
            tot_dist += graph.dist[curr][nxt]
            tot_risk += graph.risk[curr][nxt]
            rem_bat -= graph.battery[curr][nxt]
            curr = nxt
            route.append(curr)
        else:
            relay = graph.charger_relay[curr][nxt]
            if not relay:
                return None
            legs = list(relay) + [nxt]
            prev_node = curr
            for leg_idx, target in enumerate(legs):
                if not graph.feasible[prev_node][target] or rem_bat < graph.battery[prev_node][target]:
                    return None
                tot_dist += graph.dist[prev_node][target]
                tot_risk += graph.risk[prev_node][target]
                route.append(target)
                if leg_idx < len(relay):
                    rem_bat = graph.battery_capacity
                    recharges += 1
                else:
                    rem_bat -= graph.battery[prev_node][target]
                prev_node = target
            if rem_bat < reserve:
                return None
            curr = nxt

    return tot_dist, tot_risk, recharges, route