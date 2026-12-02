"""Runtime geofence: containment, clamping and breach de-bouncing.

NIDAR PS1 penalises every mission-boundary breach (-20 each, plus -20 for a
repeat by the same drone), so the fence has two jobs:

1. **Pre-flight** - reject any survey waypoint that is not at least
   ``safety_margin_m`` inside the imported boundary (and inside the altitude
   band), so the planner cannot schedule a breach.
2. **In-flight** - given the previous accepted position and the next
   commanded position, return the furthest point that is still legal.  The
   autopilot is told to hold/go there instead of crossing, and the breach is
   counted once per excursion (not once per control tick).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .geo import (
    LatLon,
    LocalFrame,
    Polygon,
    haversine_m,
    xy_clearance,
)


#: float tolerance so a waypoint trimmed to exactly the margin is not flagged
_EPS = 1e-6


@dataclass
class FenceConfig:
    safety_margin_m: float = 5.0
    ceiling_m: float = 30.0
    floor_m: float = 2.0
    #: how far inside the fence a drone must return before a new breach counts
    reset_hysteresis_m: float = 2.0

    def __post_init__(self) -> None:
        if self.safety_margin_m < 0:
            raise ValueError("safety_margin_m cannot be negative")
        if self.ceiling_m <= self.floor_m:
            raise ValueError("ceiling_m must be above floor_m")


@dataclass
class GuardVerdict:
    """Result of one fence check for one control step."""

    position: LatLon
    inside: bool
    breach: bool
    reason: str
    action: str  # "continue" | "hold" | "rth"
    clearance_m: float


@dataclass
class _DroneState:
    breaches: int = 0
    latched: bool = False


class Geofence:
    def __init__(
        self,
        area,
        config: FenceConfig | None = None,
        home: LatLon | None = None,
    ) -> None:
        if not area.polygons:
            raise ValueError("mission area has no polygons")
        self.area = area
        self.config = config or FenceConfig()
        self.home = home
        origin = area.centroid()
        self.frame = LocalFrame(origin)
        self._projected: list[tuple[list[tuple[float, float]], list[list[tuple[float, float]]]]] = []
        for poly in area.polygons:
            self._projected.append(self._project(poly))

    # -- projection -------------------------------------------------------
    def _project(self, poly: Polygon):
        outer = [self.frame.to_xy(p) for p in poly.outer]
        holes = [[self.frame.to_xy(p) for p in h] for h in poly.holes]
        return outer, holes

    def clearance_xy(self, x: float, y: float) -> float:
        """Signed clearance to the nearest boundary of any region (+ inside)."""
        return max(xy_clearance(o, h, x, y) for o, h in self._projected)

    def clearance(self, p: LatLon) -> float:
        return self.clearance_xy(*self.frame.to_xy(p))

    @property
    def area_m2(self) -> float:
        from .geo import ring_area

        total = 0.0
        for outer, holes in self._projected:
            total += ring_area(outer) - sum(ring_area(h) for h in holes)
        return total

    @property
    def area_ha(self) -> float:
        return self.area_m2 / 10_000.0

    def bbox_xy(self) -> tuple[float, float, float, float]:
        xs = [p[0] for outer, _ in self._projected for p in outer]
        ys = [p[1] for outer, _ in self._projected for p in outer]
        return (min(xs), min(ys), max(xs), max(ys))

    # -- checks -----------------------------------------------------------
    def inside(self, p: LatLon, use_margin: bool = True) -> bool:
        need = self.config.safety_margin_m if use_margin else 0.0
        return self.clearance(p) >= need - _EPS

    def violations(self, p: LatLon, altitude: float | None = None) -> list[str]:
        out: list[str] = []
        c = self.clearance(p)
        if c < -_EPS:
            out.append(f"outside mission boundary by {abs(c):.1f} m")
        elif c < self.config.safety_margin_m - _EPS:
            out.append(
                f"only {c:.1f} m from boundary (safety margin {self.config.safety_margin_m:.1f} m)"
            )
        if altitude is not None:
            if altitude > self.config.ceiling_m:
                out.append(f"altitude {altitude:.1f} m above ceiling {self.config.ceiling_m:.1f} m")
            elif altitude < self.config.floor_m:
                out.append(f"altitude {altitude:.1f} m below floor {self.config.floor_m:.1f} m")
        return out

    def clamp(self, last_good: LatLon, target: LatLon, iterations: int = 26) -> LatLon:
        """Furthest point along last_good -> target that satisfies the fence."""
        if self.inside(target):
            return target
        if not self.inside(last_good):
            # We are already outside: hold position, the caller should RTH.
            return last_good
        lo, hi = 0.0, 1.0  # lo is known good
        for _ in range(iterations):
            mid = (lo + hi) / 2
            candidate = LatLon(
                lat=last_good.lat + (target.lat - last_good.lat) * mid,
                lon=last_good.lon + (target.lon - last_good.lon) * mid,
            )
            if self.inside(candidate):
                lo = mid
            else:
                hi = mid
        return LatLon(
            lat=last_good.lat + (target.lat - last_good.lat) * lo,
            lon=last_good.lon + (target.lon - last_good.lon) * lo,
        )

    def guard(self, last_good: LatLon, commanded: LatLon, altitude: float | None = None) -> GuardVerdict:
        clearance = self.clearance(commanded)
        problems = self.violations(commanded, altitude)
        if not problems:
            return GuardVerdict(commanded, True, False, "", "continue", clearance)

        held = self.clamp(last_good, commanded)
        alt_bad = altitude is not None and (
            altitude > self.config.ceiling_m or altitude < self.config.floor_m
        )
        outside = clearance < 0
        reason = problems[0]
        if alt_bad and not outside:
            return GuardVerdict(held, True, True, reason, "hold", self.clearance(held))
        return GuardVerdict(held, self.inside(held), True, reason, "rth", self.clearance(held))

    def route_violations(self, route: list[LatLon], altitude: float | None = None) -> list[str]:
        """Pre-flight validation of a whole route, including the legs between points."""
        from .geo import xy_segment_clearance

        problems: list[str] = []
        for i, p in enumerate(route):
            for msg in self.violations(p, altitude):
                problems.append(f"waypoint {i}: {msg}")
        for i in range(len(route) - 1):
            a, b = route[i], route[i + 1]
            ax, ay = self.frame.to_xy(a)
            bx, by = self.frame.to_xy(b)
            worst = min(
                xy_segment_clearance(o, h, (ax, ay), (bx, by)) for o, h in self._projected
            )
            if worst < -1e-6:
                problems.append(
                    f"leg {i}->{i + 1} leaves the boundary by {abs(worst):.1f} m "
                    f"({haversine_m(a, b):.0f} m leg)"
                )
        return problems

    # -- launch / landing area -------------------------------------------
    def launch_pad(self, side_m: float = 3.6576) -> list[LatLon]:
        """12 ft x 12 ft launch-and-landing square (PS1 section 7)."""
        if self.home is None:
            raise ValueError("no home position set; pass --home lat,lon")
        half = side_m / 2.0
        hx, hy = self.frame.to_xy(self.home)
        corners = [
            (hx - half, hy - half),
            (hx + half, hy - half),
            (hx + half, hy + half),
            (hx - half, hy + half),
        ]
        return [self.frame.to_latlon(x, y) for x, y in corners]


class FenceMonitor:
    """Counts fence-break instances the way the scorer does (one per excursion).

    A trip outside is counted once; the latch clears only after the drone is
    back inside with ``reset_hysteresis_m`` to spare.
    """

    def __init__(self, fence: Geofence) -> None:
        self.fence = fence
        self._state: dict[str, _DroneState] = {}

    def state(self, drone_id: str) -> _DroneState:
        return self._state.setdefault(drone_id, _DroneState())

    def update(
        self,
        drone_id: str,
        last_good: LatLon,
        commanded: LatLon,
        altitude: float | None = None,
    ) -> GuardVerdict:
        st = self.state(drone_id)
        verdict = self.fence.guard(last_good, commanded, altitude)
        need = self.fence.config.safety_margin_m + self.fence.config.reset_hysteresis_m
        if verdict.breach:
            if not st.latched:
                st.latched = True
                st.breaches += 1
        elif self.fence.clearance(commanded) >= need:
            st.latched = False
        return verdict

    def breaches(self, drone_id: str) -> int:
        return self.state(drone_id).breaches

    def total_breaches(self) -> int:
        return sum(s.breaches for s in self._state.values())
