"""Build the swarm search mission and export it as KML / waypoints.

Outputs for the GCS (one mission, many drones - PS1 rule 8.13):

* ``plan.kml``       boundary + per-drone cells + per-drone lane paths
* ``plan.json``      the same data as JSON, for the GCS process
* ``droneN.waypoints``  QGC WPL 110 mission per drone (ArduPilot / PX4)
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field

from .geo import LatLon, haversine_m
from .geofence import FenceConfig, Geofence
from .kml import MissionArea, write_kml
from .partition import Cell, assign_to_drones, plan_cell, split_area


@dataclass
class DroneRoute:
    drone_id: str
    cells: list[Cell]
    waypoints: list[LatLon]

    @property
    def flight_length_m(self) -> float:
        """Total distance flown, including the turns between lanes."""
        return sum(
            haversine_m(self.waypoints[i], self.waypoints[i + 1])
            for i in range(len(self.waypoints) - 1)
        )

    @property
    def lane_length_m(self) -> float:
        """Swept (sensor-covered) distance only: the even-index pairs are lanes."""
        return sum(
            haversine_m(self.waypoints[i], self.waypoints[i + 1])
            for i in range(0, len(self.waypoints) - 1, 2)
        )


@dataclass
class SearchPlan:
    area: MissionArea
    fence: Geofence
    routes: list[DroneRoute]
    spacing_m: float
    altitude_m: float
    home: LatLon | None = None
    warnings: list[str] = field(default_factory=list)

    # -- statistics -------------------------------------------------------
    @property
    def cell_area_m2(self) -> float:
        return sum(c.area_m2 for r in self.routes for c in r.cells)

    @property
    def coverage_ratio(self) -> float:
        """Lane length x lane spacing against the area actually planned."""
        if self.cell_area_m2 <= 0:
            return 0.0
        swept = sum(r.lane_length_m for r in self.routes) * self.spacing_m
        return swept / self.cell_area_m2

    def summary(self) -> dict:
        return {
            "mission_area": {
                "name": self.area.name,
                "area_ha": round(self.fence.area_ha, 3),
                "regions": len(self.area.polygons),
            },
            "geofence": {
                "safety_margin_m": self.fence.config.safety_margin_m,
                "ceiling_m": self.fence.config.ceiling_m,
                "floor_m": self.fence.config.floor_m,
            },
            "plan": {
                "drones": len(self.routes),
                "lane_spacing_m": self.spacing_m,
                "altitude_m": self.altitude_m,
                "planned_cells": sum(len(r.cells) for r in self.routes),
                "planned_area_ha": round(self.cell_area_m2 / 10_000.0, 3),
                "coverage_ratio": round(self.coverage_ratio, 3),
                "home": None if self.home is None else list(self.home.as_tuple()),
            },
            "routes": [
                {
                    "drone": r.drone_id,
                    "cells": len(r.cells),
                    "area_ha": round(sum(c.area_m2 for c in r.cells) / 10_000.0, 3),
                    "waypoints": len(r.waypoints),
                    "lane_km": round(r.lane_length_m / 1000.0, 3),
                }
                for r in self.routes
            ],
            "warnings": self.warnings,
        }

    # -- exports ----------------------------------------------------------
    def to_kml(self) -> str:
        def build(w) -> None:
            w.add_polygon(
                "Mission boundary (imported KML)",
                [self.area.primary.outer, *self.area.primary.holes],
                "boundary",
                f"{self.fence.area_ha:.2f} ha, safety margin "
                f"{self.fence.config.safety_margin_m:.1f} m",
            )
            for poly in self.area.polygons[1:]:
                w.add_polygon("Mission boundary (extra region)", [poly.outer, *poly.holes], "boundary")

            for i, route in enumerate(self.routes):
                style = f"drone{ i % 6 + 1 }"
                for cell in route.cells:
                    ring = [self.fence.frame.to_latlon(x, y) for x, y in cell.outer]
                    w.add_polygon(
                        f"{route.drone_id} search cell {cell.index}",
                        [ring],
                        "cell",
                        f"{cell.area_m2 / 10_000.0:.3f} ha",
                    )
                path = ([self.home] if self.home is not None else []) + route.waypoints
                w.add_path(
                    f"{route.drone_id} search lanes",
                    path,
                    style.strip(),
                    altitude=self.altitude_m,
                    description=f"{len(route.waypoints)} waypoints, "
                    f"{route.lane_length_m / 1000.0:.2f} km of lanes, "
                    f"{route.flight_length_m / 1000.0:.2f} km total flight",
                )

            if self.home is not None:
                pad = self.fence.launch_pad()
                w.add_polygon(
                    "Launch / landing area (12 ft x 12 ft)",
                    [pad],
                    "home",
                    "All drones take off and land inside this square",
                )
                w.add_point("Home / RTH", self.home, "home")

        return write_kml(f"RoboSwarm search plan - {self.area.name}", build)

    def waypoints_file(self, route: DroneRoute) -> str:
        """QGC WPL 110 text mission for one drone."""
        lines = ["QGC WPL 110"]

        def to_int(deg: float) -> int:
            return int(round(deg * 1e7))

        if self.home is not None:
            lines.append(
                "\t".join(
                    [
                        "0", "1", "0", "16", "0", "0", "0", "0",
                        str(to_int(self.home.lat)), str(to_int(self.home.lon)),
                        f"{self.altitude_m:.1f}", "1",
                    ]
                )
            )
        idx = 1
        for wp in route.waypoints:
            lines.append(
                "\t".join(
                    [
                        str(idx), "0", "3", "16", "0", "0", "0", "0",
                        str(to_int(wp.lat)), str(to_int(wp.lon)),
                        f"{self.altitude_m:.1f}", "1",
                    ]
                )
            )
            idx += 1
        return "\n".join(lines) + "\n"

    def to_json(self) -> str:
        payload = self.summary()
        payload["boundary"] = {
            "regions": [
                {
                    "outer": [[p.lat, p.lon] for p in poly.outer],
                    "holes": [[[p.lat, p.lon] for p in h] for h in poly.holes],
                }
                for poly in self.area.polygons
            ]
        }
        payload["routes_detail"] = [
            {
                "drone": r.drone_id,
                "altitude_m": self.altitude_m,
                "cells": [
                    {
                        "index": c.index,
                        "area_ha": round(c.area_m2 / 10_000.0, 4),
                        "ring": [[lat, lon] for lat, lon in
                                 (self.fence.frame.to_latlon(x, y).as_tuple() for x, y in c.outer)],
                    }
                    for c in r.cells
                ],
                "waypoints": [[p.lat, p.lon] for p in r.waypoints],
            }
            for r in self.routes
        ]
        return json.dumps(payload, indent=2)


def estimate_swath(altitude_m: float, hfov_deg: float, overlap: float = 0.3) -> float:
    """Ground swath width of a downward camera, minus overlap."""
    if not (0 < hfov_deg < 180):
        raise ValueError("hfov_deg must be between 0 and 180")
    if not (0 <= overlap < 1):
        raise ValueError("overlap must be in [0, 1)")
    return 2 * altitude_m * math.tan(math.radians(hfov_deg) / 2) * (1 - overlap)


def build_plan(
    area: MissionArea,
    drone_ids: list[str],
    config: FenceConfig | None = None,
    spacing_m: float = 25.0,
    altitude_m: float = 25.0,
    home: LatLon | None = None,
    cells_per_drone: int = 2,
) -> SearchPlan:
    """Import boundary -> geofence -> divided, lane-planned swarm mission."""
    if not drone_ids:
        raise ValueError("PS1 requires at least two drones (rule 8.8)")
    fence = Geofence(area, config=config, home=home)
    if altitude_m > fence.config.ceiling_m:
        raise ValueError(
            f"search altitude {altitude_m:.0f} m is above the configured ceiling "
            f"{fence.config.ceiling_m:.0f} m"
        )

    n_cells = max(1, len(drone_ids) * cells_per_drone)
    cells = split_area(fence, n_cells)
    assignment = assign_to_drones(cells, drone_ids)

    warnings: list[str] = []
    routes: list[DroneRoute] = []
    for drone_id in drone_ids:
        wps: list[LatLon] = []
        for cell in assignment[drone_id]:
            wps.extend(plan_cell(fence, cell, spacing_m, fence.config.safety_margin_m))
        check_route = ([home] if home is not None else []) + wps
        problems = fence.route_violations(check_route, altitude_m)
        warnings.extend(f"{drone_id}: {p}" for p in problems[:5])
        routes.append(DroneRoute(drone_id=drone_id, cells=assignment[drone_id], waypoints=wps))

    unassigned = fence.area_m2 - sum(c.area_m2 for r in routes for c in r.cells)
    if unassigned > 0.01 * max(fence.area_m2, 1):
        warnings.append(
            f"{unassigned / 10_000.0:.2f} ha of the boundary is not covered by any "
            f"search cell (grid cells below minimum area)"
        )

    return SearchPlan(
        area=area,
        fence=fence,
        routes=routes,
        spacing_m=spacing_m,
        altitude_m=altitude_m,
        home=home,
        warnings=warnings,
    )
