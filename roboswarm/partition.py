"""Area division and boustrophedon lane generation for a drone swarm.

PS1 requires the drones to split the assigned area between them (rule 8.15,
scoring item 3: "area division, task allocation, parallel scouting").  We
divide the mission polygon into near-square grid cells, hand whole vertical
strips of cells to each drone, and turn every cell into a lawnmower lane
pattern whose endpoints respect the safety margin.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from .geo import (
    LatLon,
    clip_ring_to_rect,
    lane_spans,
    ring_area,
    ring_bbox,
    xy_clearance,
)

Point = tuple[float, float]


@dataclass
class Cell:
    """One clipped piece of the mission polygon assigned to one drone."""

    index: int
    row: int
    col: int
    outer: list[Point]
    holes: list[list[Point]] = field(default_factory=list)
    drone_id: str = ""

    @property
    def area_m2(self) -> float:
        return ring_area(self.outer) - sum(ring_area(h) for h in self.holes)

    def clearance_xy(self, x: float, y: float) -> float:
        return xy_clearance(self.outer, self.holes, x, y)

    def bbox(self) -> tuple[float, float, float, float]:
        return ring_bbox([self.outer])


def split_area(fence, n_cells: int, min_cell_m2: float = 50.0) -> list[Cell]:
    """Divide the fence area into roughly ``n_cells`` near-square cells."""
    if n_cells < 1:
        raise ValueError("n_cells must be >= 1")
    xmin, ymin, xmax, ymax = fence.bbox_xy()
    width, height = max(xmax - xmin, 1e-6), max(ymax - ymin, 1e-6)

    cols = max(1, round(math.sqrt(n_cells * width / height)))
    rows = max(1, math.ceil(n_cells / cols))
    while cols * rows < n_cells:
        if (width / cols) > (height / rows) and cols < n_cells:
            cols += 1
        elif rows < n_cells:
            rows += 1
        else:
            break

    cw, ch = width / cols, height / rows
    cells: list[Cell] = []
    idx = 0
    for r in range(rows):
        for c in range(cols):
            bx0, by0 = xmin + c * cw, ymin + r * ch
            bx1, by1 = bx0 + cw, by0 + ch
            for outer, holes in fence._projected:
                piece = clip_ring_to_rect(outer, bx0, by0, bx1, by1)
                if len(piece) < 3:
                    continue
                piece_holes = []
                for hole in holes:
                    clipped = clip_ring_to_rect(hole, bx0, by0, bx1, by1)
                    if len(clipped) >= 3:
                        piece_holes.append(clipped)
                cell = Cell(index=idx, row=r, col=c, outer=piece, holes=piece_holes)
                if cell.area_m2 < min_cell_m2:
                    continue
                cells.append(cell)
                idx += 1
    return cells


def assign_to_drones(cells: list[Cell], drone_ids: list[str]) -> dict[str, list[Cell]]:
    """Give each drone a contiguous strip of columns (area division)."""
    if not drone_ids:
        raise ValueError("at least one drone id required")
    if not cells:
        return {d: [] for d in drone_ids}
    cols = sorted({c.col for c in cells})
    per_drone = max(1, math.ceil(len(cols) / len(drone_ids)))
    col_to_drone = {
        col: drone_ids[min(i // per_drone, len(drone_ids) - 1)]
        for i, col in enumerate(cols)
    }

    out: dict[str, list[Cell]] = {d: [] for d in drone_ids}
    ordered = sorted(
        cells, key=lambda c: (c.col, c.row if c.col % 2 == 0 else -c.row)
    )
    for cell in ordered:
        drone_id = col_to_drone[cell.col]
        cell.drone_id = drone_id
        out[drone_id].append(cell)
    return out


def _trim_span(
    probe: "Cell", y: float, x0: float, x1: float, margin: float, step: float = 0.5
) -> tuple[float, float] | None:
    """Shrink a span until both ends clear the boundary margin."""
    if x1 - x0 <= 0:
        return None
    left, right = x0, x1
    while left < right and probe.clearance_xy(left, y) < margin:
        left += step
    while right > left and probe.clearance_xy(right, y) < margin:
        right -= step
    if right - left < 1.0:
        return None
    return (left, right)


def _spans_minus_holes(
    spans: list[tuple[float, float]], hole_spans: list[tuple[float, float]]
) -> list[tuple[float, float]]:
    """Subtract hole intervals from outer intervals (1-D boolean difference)."""
    out = spans
    for (h0, h1) in hole_spans:
        nxt: list[tuple[float, float]] = []
        for (s0, s1) in out:
            if h1 <= s0 or h0 >= s1:
                nxt.append((s0, s1))
                continue
            if s0 < h0:
                nxt.append((s0, h0))
            if s1 > h1:
                nxt.append((h1, s1))
        out = nxt
    return out


def lane_waypoints_xy(
    cell: Cell, spacing_m: float, margin_m: float, min_lane_m: float = 8.0
) -> list[Point]:
    """Boustrophedon lane endpoints for one cell, in fence xy metres."""
    if spacing_m <= 0:
        raise ValueError("lane spacing must be positive")
    xmin, ymin, xmax, ymax = cell.bbox()
    vertical = (ymax - ymin) > (xmax - xmin)

    if vertical:
        outer = [(y, x) for x, y in cell.outer]
        holes = [[(y, x) for x, y in h] for h in cell.holes]
    else:
        outer = list(cell.outer)
        holes = [list(h) for h in cell.holes]

    probe = Cell(index=cell.index, row=cell.row, col=cell.col, outer=outer, holes=holes)
    bx0, by0, bx1, by1 = probe.bbox()

    lanes: list[tuple[float, float, float]] = []
    y = by0 + spacing_m / 2
    while y < by1:
        hole_spans = [s for h in holes for s in lane_spans(h, y)]
        for (sx, ex) in _spans_minus_holes(lane_spans(outer, y), hole_spans):
            trimmed = _trim_span(probe, y, sx, ex, margin_m)
            if trimmed and trimmed[1] - trimmed[0] >= min_lane_m:
                lanes.append((y, trimmed[0], trimmed[1]))
        y += spacing_m

    if not lanes:  # tiny or very narrow cell: one centre lane
        y = (by0 + by1) / 2
        hole_spans = [s for h in holes for s in lane_spans(h, y)]
        for (sx, ex) in _spans_minus_holes(lane_spans(outer, y), hole_spans):
            trimmed = _trim_span(probe, y, sx, ex, margin_m)
            if trimmed:
                lanes.append((y, trimmed[0], trimmed[1]))

    lanes.sort(key=lambda t: t[0])
    pts: list[Point] = []
    flip = False
    for (y, sx, ex) in lanes:
        a, b = ((ex, y), (sx, y)) if flip else ((sx, y), (ex, y))
        pts.extend([a, b])
        flip = not flip

    if vertical:
        pts = [(x, y) for y, x in pts]
    return pts


def plan_cell(
    fence,
    cell: Cell,
    spacing_m: float,
    margin_m: float,
    min_lane_m: float = 8.0,
) -> list[LatLon]:
    """Lat/lon lane endpoints for one cell, trimmed to the fence margin."""
    pad = 0.05  # keep the trimmed endpoint strictly inside the margin
    return [
        fence.frame.to_latlon(x, y)
        for (x, y) in lane_waypoints_xy(cell, spacing_m, margin_m + pad, min_lane_m)
    ]
