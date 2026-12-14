"""Unit test suite for geometry intersections, battery constraints, Pareto metrics, and solvers."""

import json
import tempfile
import unittest
from pathlib import Path

from common.geometry import segment_intersects_polygon, segments_intersect
from common.graph import evaluate_tour, load_instance
from common.pareto import Solution, compute_diversity, compute_hypervolume, dominates
from exact_bb.solver import solve_exact_bb
from geo_heuristic.solver import solve_geo_heuristic
from metaheuristic.solver import solve_metaheuristic


class TestDroneMultiobjectiveRouting(unittest.TestCase):
    def test_segment_and_polygon_intersections(self) -> None:
        square = [(10.0, 10.0), (20.0, 10.0), (20.0, 20.0), (10.0, 20.0)]
        self.assertTrue(segments_intersect((0.0, 0.0), (10.0, 10.0), (0.0, 10.0), (10.0, 0.0)))
        self.assertFalse(segments_intersect((0.0, 0.0), (5.0, 0.0), (0.0, 5.0), (5.0, 5.0)))
        self.assertTrue(segment_intersects_polygon((5.0, 15.0), (25.0, 15.0), square))
        self.assertFalse(segment_intersects_polygon((0.0, 5.0), (25.0, 5.0), square))

    def test_pareto_dominance_and_metrics(self) -> None:
        s1 = Solution(100.0, 50.0, 1, (0, 1, 0))
        s2 = Solution(110.0, 55.0, 1, (0, 1, 0))
        s3 = Solution(90.0, 70.0, 1, (0, 1, 0))
        self.assertTrue(dominates(s1.objectives, s2.objectives))
        self.assertFalse(dominates(s1.objectives, s3.objectives))

        hv = compute_hypervolume([s1, s3], (150.0, 100.0, 3))
        self.assertGreater(hv, 0.0)
        div = compute_diversity([s1, s3], (80.0, 40.0, 0.0), (150.0, 100.0, 3.0))
        self.assertGreater(div, 0.0)

    def test_solvers_end_to_end(self) -> None:
        sample = {
            "name": "test_n5",
            "num_destinations": 5,
            "battery_capacity": 90.0,
            "wind": [0.2, 0.1],
            "hub": [50.0, 50.0],
            "chargers": [[20.0, 50.0], [80.0, 50.0]],
            "destinations": [[30.0, 30.0], [70.0, 30.0], [70.0, 70.0], [30.0, 70.0], [50.0, 20.0]],
            "no_fly_polygons": [
                [[42.0, 34.0], [58.0, 34.0], [58.0, 42.0], [42.0, 42.0]],
                [[42.0, 58.0], [58.0, 58.0], [58.0, 66.0], [42.0, 66.0]],
                [[10.0, 10.0], [16.0, 10.0], [16.0, 16.0], [10.0, 16.0]],
            ],
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sample.json"
            path.write_text(json.dumps(sample), encoding="utf-8")
            graph = load_instance(path)

            bb_sols, completed = solve_exact_bb(graph, time_limit_sec=2.0)
            geo_sols = solve_geo_heuristic(graph)
            meta_sols = solve_metaheuristic(graph, seed=123, iterations=300)

            self.assertTrue(completed)
            for front in (bb_sols, geo_sols, meta_sols):
                self.assertGreater(len(front), 0)
                for sol in front:
                    self.assertEqual(sol.route[0], 0)
                    self.assertEqual(sol.route[-1], 0)
                    visited_dests = {v for v in sol.route if 1 <= v <= 5}
                    self.assertEqual(visited_dests, {1, 2, 3, 4, 5})


if __name__ == "__main__":
    unittest.main()