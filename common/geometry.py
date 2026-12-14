"""2D computational geometry primitives for segment and polygon intersection tests."""

from typing import Sequence

Point = tuple[float, float]
Polygon = Sequence[Point]
EPS = 1e-9


def orientation(p: Point, q: Point, r: Point) -> int:
    """Return orientation of ordered triplet (p, q, r): 0=collinear, 1=CW, 2=CCW."""
    val = (q[1] - p[1]) * (r[0] - q[0]) - (q[0] - p[0]) * (r[1] - q[1])
    if abs(val) <= EPS:
        return 0
    return 1 if val > 0 else 2


def on_segment(p: Point, q: Point, r: Point) -> bool:
    """Check whether collinear point q lies on closed segment pr."""
    return (
        min(p[0], r[0]) - EPS <= q[0] <= max(p[0], r[0]) + EPS
        and min(p[1], r[1]) - EPS <= q[1] <= max(p[1], r[1]) + EPS
    )


def segments_intersect(p1: Point, q1: Point, p2: Point, q2: Point) -> bool:
    """Determine if closed line segments p1q1 and p2q2 intersect."""
    o1 = orientation(p1, q1, p2)
    o2 = orientation(p1, q1, q2)
    o3 = orientation(p2, q2, p1)
    o4 = orientation(p2, q2, q1)

    if o1 != o2 and o3 != o4:
        return True
    if o1 == 0 and on_segment(p1, p2, q1):
        return True
    if o2 == 0 and on_segment(p1, q2, q1):
        return True
    if o3 == 0 and on_segment(p2, p1, q2):
        return True
    if o4 == 0 and on_segment(p2, q1, q2):
        return True
    return False


def point_in_polygon(pt: Point, polygon: Polygon) -> bool:
    """Test whether a point lies strictly inside a simple polygon via ray casting."""
    x, y = pt
    inside = False
    n = len(polygon)
    j = n - 1
    for i in range(n):
        xi, yi = polygon[i]
        xj, yj = polygon[j]
        if ((yi > y) != (yj > y)) and (
            x < (xj - xi) * (y - yi) / (yj - yi + 1e-15) + xi
        ):
            inside = not inside
        j = i
    return inside


def segment_intersects_polygon(p1: Point, q1: Point, polygon: Polygon) -> bool:
    """Check if segment p1q1 crosses any edge or enters the interior of polygon."""
    n = len(polygon)
    for i in range(n):
        edge_a = polygon[i]
        edge_b = polygon[(i + 1) % n]
        if segments_intersect(p1, q1, edge_a, edge_b):
            return True
    mid = ((p1[0] + q1[0]) * 0.5, (p1[1] + q1[1]) * 0.5)
    return point_in_polygon(p1, polygon) or point_in_polygon(q1, polygon) or point_in_polygon(mid, polygon)