"""Planar / spherical geometry helpers for mission-boundary work.

Everything here is stdlib-only so it can run on a companion computer or a
GCS laptop without network access (NIDAR rule 8.4 / PS1 section 5: no
external network, no cloud services during the mission).

Distances are metres.  Areas are square metres.  The local frame is a
tangent-plane (equirectangular) projection centred on the polygon, which
is accurate to well under a metre over the 10-hectare PS1 search area.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

EARTH_RADIUS_M = 6371008.8


@dataclass(frozen=True)
class LatLon:
    """WGS-84 point.  KML stores lon,lat - this class stores lat,lon."""

    lat: float
    lon: float

    def __str__(self) -> str:  # KML coordinate order
        return f"{self.lon:.8f},{self.lat:.8f}"

    def as_tuple(self) -> tuple[float, float]:
        return (self.lat, self.lon)


def haversine_m(a: LatLon, b: LatLon) -> float:
    p1, p2 = math.radians(a.lat), math.radians(b.lat)
    dp = p2 - p1
    dl = math.radians(b.lon - a.lon)
    h = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * EARTH_RADIUS_M * math.asin(min(1.0, math.sqrt(h)))


class LocalFrame:
    """Metre-based east/north plane centred on `origin`."""

    def __init__(self, origin: LatLon) -> None:
        self.origin = origin
        self._lat0 = math.radians(origin.lat)
        self._cos_lat0 = math.cos(self._lat0)
        self.m_per_deg_lat = math.radians(1) * EARTH_RADIUS_M
        self.m_per_deg_lon = self.m_per_deg_lat * self._cos_lat0

    def to_xy(self, p: LatLon) -> tuple[float, float]:
        x = (p.lon - self.origin.lon) * self.m_per_deg_lon
        y = (p.lat - self.origin.lat) * self.m_per_deg_lat
        return (x, y)

    def to_latlon(self, x: float, y: float) -> LatLon:
        return LatLon(
            lat=self.origin.lat + y / self.m_per_deg_lat,
            lon=self.origin.lon + x / self.m_per_deg_lon,
        )


# --------------------------------------------------------------------------
# xy-space primitives (rings are lists of (x, y) tuples, not closed)
# --------------------------------------------------------------------------


def point_in_ring(x: float, y: float, ring: list[tuple[float, float]]) -> bool:
    """Even-odd ray casting.  Boundary points are implementation-defined."""
    inside = False
    n = len(ring)
    if n < 3:
        return False
    for i in range(n):
        x1, y1 = ring[i]
        x2, y2 = ring[(i + 1) % n]
        if (y1 > y) != (y2 > y):
            xt = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
            if x < xt:
                inside = not inside
    return inside


def _seg_seg_distance(
    ax: float, ay: float, bx: float, by: float,
    cx: float, cy: float, dx: float, dy: float,
) -> float:
    """Minimum distance between segment AB and segment CD (2-D)."""
    if _segments_intersect(ax, ay, bx, by, cx, cy, dx, dy):
        return 0.0
    return min(
        _point_seg_distance(ax, ay, cx, cy, dx, dy),
        _point_seg_distance(bx, by, cx, cy, dx, dy),
        _point_seg_distance(cx, cy, ax, ay, bx, by),
        _point_seg_distance(dx, dy, ax, ay, bx, by),
    )


def _cross(ox: float, oy: float, ax: float, ay: float, bx: float, by: float) -> float:
    return (ax - ox) * (by - oy) - (ay - oy) * (bx - ox)


def _segments_intersect(ax, ay, bx, by, cx, cy, dx, dy) -> bool:
    d1 = _cross(cx, cy, dx, dy, ax, ay)
    d2 = _cross(cx, cy, dx, dy, bx, by)
    d3 = _cross(ax, ay, bx, by, cx, cy)
    d4 = _cross(ax, ay, bx, by, dx, dy)
    if ((d1 > 0) != (d2 > 0)) and ((d3 > 0) != (d4 > 0)):
        return True
    return False


def _point_seg_distance(
    px: float, py: float, ax: float, ay: float, bx: float, by: float
) -> float:
    vx, vy = bx - ax, by - ay
    wx, wy = px - ax, py - ay
    denom = vx * vx + vy * vy
    if denom == 0.0:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, (wx * vx + wy * vy) / denom))
    return math.hypot(px - (ax + t * vx), py - (ay + t * vy))


def ring_distance(ring: list[tuple[float, float]], x: float, y: float) -> float:
    """Distance from a point to the nearest edge of a ring."""
    n = len(ring)
    if n == 0:
        return float("inf")
    if n == 1:
        return math.hypot(x - ring[0][0], y - ring[0][1])
    best = float("inf")
    for i in range(n):
        ax, ay = ring[i]
        bx, by = ring[(i + 1) % n]
        best = min(best, _point_seg_distance(x, y, ax, ay, bx, by))
    return best


def ring_area(ring: list[tuple[float, float]]) -> float:
    """Unsigned shoelace area."""
    n = len(ring)
    if n < 3:
        return 0.0
    s = 0.0
    for i in range(n):
        x1, y1 = ring[i]
        x2, y2 = ring[(i + 1) % n]
        s += x1 * y2 - x2 * y1
    return abs(s) / 2.0


def ring_perimeter(ring: list[tuple[float, float]]) -> float:
    n = len(ring)
    return sum(
        math.hypot(ring[(i + 1) % n][0] - ring[i][0], ring[(i + 1) % n][1] - ring[i][1])
        for i in range(n)
    )


def xy_contains(
    outer: list[tuple[float, float]],
    holes: list[list[tuple[float, float]]],
    x: float,
    y: float,
) -> bool:
    if not point_in_ring(x, y, outer):
        return False
    return not any(point_in_ring(x, y, h) for h in holes)


def xy_boundary_distance(
    outer: list[tuple[float, float]],
    holes: list[list[tuple[float, float]]],
    x: float,
    y: float,
) -> float:
    d = ring_distance(outer, x, y)
    for h in holes:
        d = min(d, ring_distance(h, x, y))
    return d


def xy_clearance(
    outer: list[tuple[float, float]],
    holes: list[list[tuple[float, float]]],
    x: float,
    y: float,
) -> float:
    """Signed distance to the boundary: positive inside, negative outside."""
    d = xy_boundary_distance(outer, holes, x, y)
    return d if xy_contains(outer, holes, x, y) else -d


def xy_segment_clearance(
    outer: list[tuple[float, float]],
    holes: list[list[tuple[float, float]]],
    p0: tuple[float, float],
    p1: tuple[float, float],
    sample_m: float = 0.5,
) -> float:
    """Approximate minimum signed clearance along the segment p0-p1.

    Sampled rather than closed-form: exact for the straight survey legs we
    use (which never cross the boundary) and cheap enough at 0.5 m steps.
    """
    (x0, y0), (x1, y1) = p0, p1
    length = math.hypot(x1 - x0, y1 - y0)
    steps = max(1, int(math.ceil(length / sample_m)))
    worst = float("inf")
    for i in range(steps + 1):
        t = i / steps
        worst = min(worst, xy_clearance(outer, holes, x0 + t * (x1 - x0), y0 + t * (y1 - y0)))
    return worst


# --------------------------------------------------------------------------
# Clipping (Sutherland-Hodgman against a convex rectangle)
# --------------------------------------------------------------------------


def clip_ring_to_rect(
    ring: list[tuple[float, float]],
    xmin: float,
    ymin: float,
    xmax: float,
    ymax: float,
) -> list[tuple[float, float]]:
    """Clip an arbitrary (possibly concave) ring to an axis-aligned box."""
    pts = list(ring)
    for inside, split in (
        (lambda p, k=xmin: p[0] >= k, lambda a, b, k=xmin: _lerp_x(a, b, k)),
        (lambda p, k=xmax: p[0] <= k, lambda a, b, k=xmax: _lerp_x(a, b, k)),
        (lambda p, k=ymin: p[1] >= k, lambda a, b, k=ymin: _lerp_y(a, b, k)),
        (lambda p, k=ymax: p[1] <= k, lambda a, b, k=ymax: _lerp_y(a, b, k)),
    ):
        if not pts:
            break
        out: list[tuple[float, float]] = []
        prev = pts[-1]
        prev_in = inside(prev)
        for cur in pts:
            cur_in = inside(cur)
            if cur_in:
                if not prev_in:
                    out.append(split(prev, cur))
                out.append(cur)
            elif prev_in:
                out.append(split(prev, cur))
            prev, prev_in = cur, cur_in
        pts = out
    return pts


def _lerp_x(a, b, k: float):
    t = 0.0 if b[0] == a[0] else (k - a[0]) / (b[0] - a[0])
    return (k, a[1] + t * (b[1] - a[1]))


def _lerp_y(a, b, k: float):
    t = 0.0 if b[1] == a[1] else (k - a[1]) / (b[1] - a[1])
    return (a[0] + t * (b[0] - a[0]), k)


# --------------------------------------------------------------------------
# Scanline intersection (used for boustrophedon survey lanes)
# --------------------------------------------------------------------------


def lane_spans(
    ring: list[tuple[float, float]], y: float
) -> list[tuple[float, float]]:
    """Sorted (x_start, x_end) spans of a ring at scanline y (even-odd rule)."""
    xs: list[float] = []
    n = len(ring)
    for i in range(n):
        x1, y1 = ring[i]
        x2, y2 = ring[(i + 1) % n]
        if (y1 > y) != (y2 > y):
            xs.append(x1 + (y - y1) * (x2 - x1) / (y2 - y1))
    xs.sort()
    return [(xs[i], xs[i + 1]) for i in range(0, len(xs) - 1, 2)]


def ring_bbox(rings: list[list[tuple[float, float]]]) -> tuple[float, float, float, float]:
    xs = [p[0] for r in rings for p in r]
    ys = [p[1] for r in rings for p in r]
    return (min(xs), min(ys), max(xs), max(ys))


# --------------------------------------------------------------------------
# Polygon container
# --------------------------------------------------------------------------


@dataclass
class Polygon:
    """A KML polygon: one outer ring plus optional holes, in lat/lon."""

    outer: list[LatLon]
    holes: list[list[LatLon]] = field(default_factory=list)
    altitude: float | None = None

    def bbox(self) -> tuple[float, float, float, float]:
        lats = [p.lat for p in self.outer]
        lons = [p.lon for p in self.outer]
        return (min(lats), min(lons), max(lats), max(lons))

    def centroid(self) -> LatLon:
        lats = [p.lat for p in self.outer]
        lons = [p.lon for p in self.outer]
        return LatLon(sum(lats) / len(lats), sum(lons) / len(lons))
