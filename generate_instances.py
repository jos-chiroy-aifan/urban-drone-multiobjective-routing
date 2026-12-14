"""Generate synthetic urban drone routing JSON instances for N = 10, 15, 20, 25."""

import json
import math
import random
from pathlib import Path
from common.geometry import Point, point_in_polygon
from common.graph import load_instance

INSTANCE_SIZES = [10, 15, 20, 25]


def _build_no_fly_polygons() -> list[list[Point]]:
    """Define four non-overlapping polygonal no-fly zones across a 100x100 urban grid."""
    return [
        [(22.0, 22.0), (36.0, 22.0), (36.0, 36.0), (22.0, 36.0)],
        [(62.0, 20.0), (78.0, 24.0), (74.0, 38.0), (60.0, 34.0)],
        [(24.0, 64.0), (40.0, 62.0), (38.0, 78.0), (22.0, 76.0)],
        [(60.0, 62.0), (76.0, 62.0), (76.0, 78.0), (60.0, 78.0)],
    ]


def _sample_valid_point(
    rng: random.Random, polygons: list[list[Point]], existing: list[Point], min_sep: float = 4.0
) -> Point:
    """Sample a 2D coordinate strictly outside all no-fly polygons and separated from existing nodes."""
    while True:
        pt = (round(rng.uniform(6.0, 94.0), 2), round(rng.uniform(6.0, 94.0), 2))
        if any(point_in_polygon(pt, poly) for poly in polygons):
            continue
        if any(math.hypot(pt[0] - ex[0], pt[1] - ex[1]) < min_sep for ex in existing):
            continue
        return pt


def generate_all_instances(output_dir: str = "instances", seed: int = 2026) -> list[Path]:
    """Generate and validate JSON benchmark instances for N = 10, 15, 20, 25."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    polygons = _build_no_fly_polygons()
    hub: Point = (50.0, 50.0)
    chargers: list[Point] = [(14.0, 50.0), (50.0, 14.0), (86.0, 50.0), (50.0, 86.0)]

    created_files: list[Path] = []
    for n in INSTANCE_SIZES:
        rng = random.Random(seed + n * 17)
        occupied = [hub] + chargers
        destinations: list[Point] = []
        for _ in range(n):
            pt = _sample_valid_point(rng, polygons, occupied, min_sep=3.5)
            destinations.append(pt)
            occupied.append(pt)

        payload = {
            "name": f"urban_n{n}",
            "num_destinations": n,
            "battery_capacity": 165.0,
            "wind": [0.35, -0.20],
            "hub": list(hub),
            "chargers": [list(c) for c in chargers],
            "destinations": [list(d) for d in destinations],
            "no_fly_polygons": [[list(v) for v in poly] for poly in polygons],
        }

        file_path = out_path / f"instance_n{n}.json"
        file_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

        # Verify graph connectivity on loaded instance
        graph = load_instance(file_path)
        for v in graph.destination_ids:
            has_in = any(graph.feasible[u][v] for u in range(graph.total_vertices) if u != v)
            has_out = any(graph.feasible[v][w] for w in range(graph.total_vertices) if w != v)
            assert has_in and has_out, f"Disconnected vertex {v} in {file_path}"

        created_files.append(file_path)
        print(f"Generated {file_path} (N={n}, polygons={len(polygons)})")

    return created_files


if __name__ == "__main__":
    generate_all_instances()