"""Pareto dominance archive, exact 3D hypervolume, and front diversity metrics."""

import math
from dataclasses import dataclass
from typing import Iterable, Sequence


@dataclass(frozen=True, slots=True)
class Solution:
    """Multi-objective route solution (distance, risk, recharge count)."""

    distance: float
    risk: float
    recharges: int
    route: tuple[int, ...]

    @property
    def objectives(self) -> tuple[float, float, int]:
        return (self.distance, self.risk, self.recharges)


def dominates(a: tuple[float, float, int], b: tuple[float, float, int]) -> bool:
    """Return True if objective vector a Pareto-dominates b (minimization)."""
    return (
        a[0] <= b[0]
        and a[1] <= b[1]
        and a[2] <= b[2]
        and (a[0] < b[0] or a[1] < b[1] or a[2] < b[2])
    )


class ParetoArchive:
    """Maintains a deduplicated set of mutually non-dominated solutions."""

    def __init__(self) -> None:
        self.solutions: list[Solution] = []

    def add(self, candidate: Solution) -> bool:
        """Insert candidate if non-dominated; prune dominated entries."""
        cand_obj = candidate.objectives
        for existing in self.solutions:
            ex_obj = existing.objectives
            if dominates(ex_obj, cand_obj):
                return False
            if (
                abs(ex_obj[0] - cand_obj[0]) < 1e-6
                and abs(ex_obj[1] - cand_obj[1]) < 1e-6
                and ex_obj[2] == cand_obj[2]
            ):
                return False

        self.solutions = [
            s for s in self.solutions if not dominates(cand_obj, s.objectives)
        ]
        self.solutions.append(candidate)
        return True

    def extend(self, candidates: Iterable[Solution]) -> None:
        for cand in candidates:
            self.add(cand)


def compute_hypervolume(
    front: Sequence[Solution], ref_point: tuple[float, float, int]
) -> float:
    """Compute exact 3D dominated hypervolume relative to ref_point (dist, risk, recharges)."""
    if not front:
        return 0.0

    ref_d, ref_r, ref_c = ref_point
    valid = [
        s for s in front if s.distance < ref_d and s.risk < ref_r and s.recharges < ref_c
    ]
    if not valid:
        return 0.0

    max_c = int(ref_c)
    total_hv = 0.0

    for c_level in range(max_c):
        slice_pts = [(s.distance, s.risk) for s in valid if s.recharges <= c_level]
        if not slice_pts:
            continue
        slice_pts.sort(key=lambda p: (p[0], p[1]))
        nd_2d: list[tuple[float, float]] = []
        best_r = ref_r
        for d, r in slice_pts:
            if r < best_r:
                nd_2d.append((d, r))
                best_r = r

        area_2d = 0.0
        curr_r = ref_r
        for idx, (d, r) in enumerate(nd_2d):
            next_d = nd_2d[idx + 1][0] if idx + 1 < len(nd_2d) else ref_d
            area_2d += (next_d - d) * (curr_r - r)
            curr_r = r
        total_hv += area_2d

    return total_hv


def compute_diversity(
    front: Sequence[Solution],
    min_bounds: tuple[float, float, float],
    max_bounds: tuple[float, float, float],
) -> float:
    """Compute mean normalized Euclidean distance between consecutive sorted solutions."""
    if len(front) < 2:
        return 0.0

    spans = [
        max(max_bounds[i] - min_bounds[i], 1e-9) for i in range(3)
    ]
    norm_pts = sorted(
        [
            (
                (s.distance - min_bounds[0]) / spans[0],
                (s.risk - min_bounds[1]) / spans[1],
                (s.recharges - min_bounds[2]) / spans[2],
            )
            for s in front
        ]
    )

    dists = [
        math.sqrt(sum((norm_pts[i + 1][k] - norm_pts[i][k]) ** 2 for k in range(3)))
        for i in range(len(norm_pts) - 1)
    ]
    return sum(dists) / len(dists)