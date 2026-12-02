"""Tests for the RoboSwarm KML importer / geofence / swarm planner."""

from __future__ import annotations

import json
import math
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from tempfile import TemporaryDirectory

from roboswarm import (
    FenceConfig,
    FenceMonitor,
    Geofence,
    KmlError,
    LatLon,
    build_plan,
    estimate_swath,
    haversine_m,
    parse_kml,
    write_area_kml,
)
from roboswarm.geo import (
    clip_ring_to_rect,
    lane_spans,
    point_in_ring,
    ring_area,
)
from roboswarm.partition import lane_waypoints_xy, split_area
from roboswarm.cli import main as cli_main

EXAMPLE = Path(__file__).resolve().parent.parent / "examples" / "nidar_10ha.kml"

KML_TEMPLATE = """<?xml version="1.0" encoding="UTF-8"?>
<kml xmlns="http://www.opengis.net/kml/2.2">
  <Document>
    <name>{name}</name>
    <Placemark>
      <name>{name}</name>
      {geometry}
    </Placemark>
  </Document>
</kml>
"""


def polygon_kml(coords: str, holes: list[str] | None = None, name: str = "test") -> str:
    inner = "".join(
        f"<innerBoundaryIs><LinearRing><coordinates>{h}</coordinates></LinearRing></innerBoundaryIs>"
        for h in (holes or [])
    )
    geometry = (
        "<Polygon><outerBoundaryIs><LinearRing><coordinates>"
        f"{coords}"
        "</coordinates></LinearRing></outerBoundaryIs>"
        f"{inner}</Polygon>"
    )
    return KML_TEMPLATE.format(name=name, geometry=geometry)


# 100 m x 100 m square around 12.9700 / 77.5900 (lat,lon)
LAT0, LON0 = 12.9700, 77.5900
M_LAT = 110574.0
M_LON = 108_400.0
SIDE = 100.0


def square_coords(lat0=LAT0, lon0=LON0, side=SIDE) -> str:
    dlat = side / M_LAT
    dlon = side / M_LON
    pts = [
        (lon0, lat0),
        (lon0 + dlon, lat0),
        (lon0 + dlon, lat0 + dlat),
        (lon0, lat0 + dlat),
        (lon0, lat0),
    ]
    return "\n".join(f"{lon:.8f},{lat:.8f},0" for lon, lat in pts)


class TestGeometry(unittest.TestCase):
    def test_point_in_ring_concave(self):
        ring = [(0, 0), (10, 0), (10, 3), (3, 3), (3, 10), (0, 10)]
        self.assertTrue(point_in_ring(1, 1, ring))
        self.assertTrue(point_in_ring(9, 1, ring))
        self.assertFalse(point_in_ring(9, 9, ring))

    def test_ring_area(self):
        self.assertAlmostEqual(ring_area([(0, 0), (10, 0), (10, 5), (0, 5)]), 50.0)

    def test_clip_to_rect(self):
        ring = [(-5, -5), (15, -5), (15, 15), (-5, 15)]
        clipped = clip_ring_to_rect(ring, 0, 0, 10, 10)
        self.assertAlmostEqual(ring_area(clipped), 100.0, places=6)
        self.assertTrue(all(0 <= x <= 10 and 0 <= y <= 10 for x, y in clipped))

    def test_clip_concave_ring(self):
        ring = [(0, 0), (10, 0), (10, 3), (3, 3), (3, 10), (0, 10)]
        clipped = clip_ring_to_rect(ring, -1, -1, 4, 4)
        # box keeps the bottom bar (x 0..4, y 0..3 = 12) and the top stub (x 0..3, y 3..4 = 3)
        expected = 4 * 3 + 3 * 1
        self.assertAlmostEqual(ring_area(clipped), expected, places=6)

    def test_lane_spans_pairs(self):
        ring = [(0, 0), (10, 0), (10, 10), (0, 10)]
        self.assertEqual(lane_spans(ring, 5.0), [(0.0, 10.0)])


class TestKmlImport(unittest.TestCase):
    def test_example_is_ten_hectares(self):
        area = parse_kml(EXAMPLE)
        fence = Geofence(area)
        self.assertAlmostEqual(fence.area_ha, 10.0, delta=0.05)
        self.assertEqual(len(area.polygons), 1)

    def test_coordinate_order_is_lon_lat(self):
        area = parse_kml(EXAMPLE)
        first = area.primary.outer[0]
        self.assertAlmostEqual(first.lat, 12.9700, places=5)
        self.assertAlmostEqual(first.lon, 77.5900, places=5)

    def test_closing_vertex_is_dropped(self):
        area = parse_kml(polygon_kml(square_coords()))
        self.assertEqual(len(area.primary.outer), 4)

    def test_whitespace_and_altitude(self):
        coords = "\n   77.5900,12.9700,30   77.5910,12.9700,30\n77.5910,12.9710,30\n77.5900,12.9710,30\n"
        area = parse_kml(polygon_kml(coords))
        self.assertEqual(len(area.primary.outer), 4)
        self.assertAlmostEqual(area.primary.outer[1].lon, 77.5910)

    def test_hole_is_imported(self):
        hole = "77.5903,12.9703,0 77.5905,12.9703,0 77.5905,12.9705,0 77.5903,12.9705,0 77.5903,12.9703,0"
        area = parse_kml(polygon_kml(square_coords(), holes=[hole]))
        self.assertEqual(len(area.primary.holes), 1)
        fence = Geofence(area)
        hole_ring = area.primary.holes[0]
        centre = LatLon(
            sum(p.lat for p in hole_ring) / len(hole_ring),
            sum(p.lon for p in hole_ring) / len(hole_ring),
        )
        self.assertLess(fence.clearance(centre), 0.0)
        self.assertTrue(any("outside" in v for v in fence.violations(centre)))

    def test_multigeometry(self):
        geometry = (
            "<MultiGeometry>"
            "<Polygon><outerBoundaryIs><LinearRing><coordinates>"
            f"{square_coords()}"
            "</coordinates></LinearRing></outerBoundaryIs></Polygon>"
            "<Polygon><outerBoundaryIs><LinearRing><coordinates>"
            f"{square_coords(lat0=LAT0 + 0.002, lon0=LON0 + 0.002)}"
            "</coordinates></LinearRing></outerBoundaryIs></Polygon>"
            "</MultiGeometry>"
        )
        area = parse_kml(KML_TEMPLATE.format(name="multi", geometry=geometry))
        self.assertEqual(len(area.polygons), 2)
        self.assertAlmostEqual(Geofence(area).area_ha, 2.0, delta=0.05)

    def test_linestring_only_is_rejected(self):
        geometry = (
            "<LineString><coordinates>77.59,12.97,0 77.60,12.98,0</coordinates></LineString>"
        )
        with self.assertRaises(KmlError):
            parse_kml(KML_TEMPLATE.format(name="bad", geometry=geometry))

    def test_roundtrip_write(self):
        area = parse_kml(EXAMPLE)
        kml = write_area_kml(area)
        ET.fromstring(kml)  # must be well-formed
        again = parse_kml(kml)
        self.assertAlmostEqual(
            Geofence(again).area_ha, Geofence(area).area_ha, places=6
        )


class TestGeofence(unittest.TestCase):
    def setUp(self):
        self.area = parse_kml(polygon_kml(square_coords()))
        self.fence = Geofence(self.area, FenceConfig(safety_margin_m=5.0, ceiling_m=30.0))
        self.centre = self.area.centroid()

    def offset(self, north_m: float, east_m: float) -> LatLon:
        return LatLon(
            self.centre.lat + north_m / M_LAT, self.centre.lon + east_m / M_LON
        )

    def test_margin_is_enforced(self):
        self.assertTrue(self.fence.inside(self.offset(0, 0)))
        self.assertFalse(self.fence.inside(self.offset(48, 0)))   # 2 m inside edge
        self.assertTrue(self.fence.inside(self.offset(40, 0)))    # 10 m inside

    def test_clearance_sign(self):
        self.assertGreater(self.fence.clearance(self.offset(0, 0)), 49.0)
        self.assertLess(self.fence.clearance(self.offset(0, 80)), 0.0)

    def test_altitude_band(self):
        p = self.offset(0, 0)
        self.assertEqual(self.fence.violations(p, 25.0), [])
        self.assertTrue(any("ceiling" in v for v in self.fence.violations(p, 40.0)))
        self.assertTrue(any("floor" in v for v in self.fence.violations(p, 0.5)))

    def test_clamp_stops_short_of_boundary(self):
        start = self.offset(0, 0)
        target = self.offset(0, 300)  # far outside, east
        held = self.fence.clamp(start, target)
        self.assertTrue(self.fence.inside(held))
        self.assertLess(haversine_m(start, held), 50.0)
        self.assertGreater(haversine_m(start, held), 40.0)

    def test_guard_verdict(self):
        start = self.offset(0, 0)
        ok = self.fence.guard(start, self.offset(0, 10))
        self.assertFalse(ok.breach)
        self.assertEqual(ok.action, "continue")

        bad = self.fence.guard(start, self.offset(0, 200))
        self.assertTrue(bad.breach)
        self.assertEqual(bad.action, "rth")
        self.assertTrue(self.fence.inside(bad.position))

    def test_monitor_counts_one_instance_per_excursion(self):
        monitor = FenceMonitor(self.fence)
        start = self.offset(0, 0)
        for k in range(5):
            monitor.update("drone1", start, self.offset(0, 200 + k))
        self.assertEqual(monitor.breaches("drone1"), 1)

        # back inside, then out again -> second instance
        monitor.update("drone1", start, self.offset(0, 0))
        monitor.update("drone1", start, self.offset(0, 200))
        self.assertEqual(monitor.breaches("drone1"), 2)
        self.assertEqual(monitor.breaches("drone2"), 0)

    def test_launch_pad_is_twelve_feet(self):
        fence = Geofence(self.area, FenceConfig(), home=self.centre)
        pad = fence.launch_pad()
        self.assertEqual(len(pad), 4)
        side = haversine_m(pad[0], pad[1])
        self.assertAlmostEqual(side, 3.6576, delta=0.15)


class TestSwarmPlan(unittest.TestCase):
    def setUp(self):
        self.area = parse_kml(EXAMPLE)
        self.config = FenceConfig(safety_margin_m=8.0, ceiling_m=30.0)
        self.home = LatLon(12.9704, 77.5904)

    def test_two_drone_plan_stays_inside_fence(self):
        plan = build_plan(
            self.area, ["drone1", "drone2"], self.config,
            spacing_m=25.0, altitude_m=25.0, home=self.home,
        )
        self.assertEqual(len(plan.routes), 2)
        self.assertTrue(all(r.waypoints for r in plan.routes))
        fence = plan.fence
        for route in plan.routes:
            self.assertEqual(
                fence.route_violations([self.home, *route.waypoints], 25.0), []
            )
            for wp in route.waypoints:
                self.assertGreaterEqual(fence.clearance(wp), 8.0 - 0.5)
            self.assertGreater(route.lane_length_m, 100.0)

    def test_area_is_fully_distributed(self):
        plan = build_plan(
            self.area, ["d1", "d2", "d3"], self.config,
            spacing_m=20.0, altitude_m=20.0,
        )
        planned = sum(c.area_m2 for r in plan.routes for c in r.cells)
        self.assertAlmostEqual(planned / plan.fence.area_m2, 1.0, delta=0.02)
        self.assertGreater(plan.coverage_ratio, 0.8)
        self.assertLess(plan.coverage_ratio, 1.05)

    def test_waypoints_file_format(self):
        plan = build_plan(
            self.area, ["drone1", "drone2"], self.config,
            spacing_m=25.0, altitude_m=25.0, home=self.home,
        )
        text = plan.waypoints_file(plan.routes[0])
        lines = text.strip().splitlines()
        self.assertEqual(lines[0], "QGC WPL 110")
        self.assertEqual(len(lines), len(plan.routes[0].waypoints) + 2)  # home + header
        fields = lines[1].split("\t")
        self.assertEqual(len(fields), 12)
        self.assertEqual(fields[2], "0")  # home frame
        self.assertEqual(lines[2].split("\t")[2], "3")  # relative alt

    def test_plan_kml_is_wellformed_and_contains_drones(self):
        plan = build_plan(
            self.area, ["drone1", "drone2"], self.config,
            spacing_m=25.0, altitude_m=25.0, home=self.home,
        )
        kml = plan.to_kml()
        ET.fromstring(kml)
        self.assertIn("drone1 search lanes", kml)
        self.assertIn("drone2 search lanes", kml)
        self.assertIn("Mission boundary", kml)
        self.assertIn("Launch / landing area", kml)

    def test_altitude_above_ceiling_rejected(self):
        with self.assertRaises(ValueError):
            build_plan(self.area, ["d1", "d2"], self.config, altitude_m=60.0)

    def test_swath_estimation(self):
        self.assertAlmostEqual(estimate_swath(20.0, 90.0, 0.0), 40.0, places=6)
        self.assertLess(estimate_swath(20.0, 90.0, 0.5), estimate_swath(20.0, 90.0, 0.1))

    def test_json_summary(self):
        plan = build_plan(
            self.area, ["d1", "d2"], self.config, spacing_m=25.0, altitude_m=25.0
        )
        payload = json.loads(plan.to_json())
        self.assertEqual(payload["plan"]["drones"], 2)
        self.assertAlmostEqual(payload["mission_area"]["area_ha"], 10.0, delta=0.05)
        self.assertEqual(len(payload["routes_detail"][0]["waypoints"]), len(plan.routes[0].waypoints))


class TestCli(unittest.TestCase):
    def test_import_and_plan_end_to_end(self):
        with TemporaryDirectory() as tmp:
            self.assertEqual(
                cli_main(["import-kml", str(EXAMPLE), "--out-dir", tmp]), 0
            )
            self.assertTrue(Path(tmp, "boundary.kml").exists())
            self.assertEqual(
                cli_main([
                    "plan", str(EXAMPLE), "--drones", "3", "--spacing", "25",
                    "--altitude", "25", "--margin", "8",
                    "--home", "12.9704,77.5904", "--out-dir", tmp,
                ]),
                0,
            )
            for name in ("plan.kml", "plan.json", "drone1.waypoints", "drone3.waypoints"):
                self.assertTrue(Path(tmp, name).exists(), name)

    def test_check_rejects_point_outside(self):
        code = cli_main(["check", str(EXAMPLE), "--point", "12.9690,77.5900"])
        self.assertEqual(code, 1)

    def test_check_track_file(self):
        with TemporaryDirectory() as tmp:
            track = Path(tmp, "track.csv")
            track.write_text("12.9710,77.5910,20\n12.9711,77.5911,20\n", encoding="utf-8")
            code = cli_main(["check", str(EXAMPLE), "--track", str(track)])
        self.assertEqual(code, 0)


class TestPartition(unittest.TestCase):
    def test_split_covers_area(self):
        fence = Geofence(parse_kml(EXAMPLE))
        cells = split_area(fence, 6)
        self.assertGreaterEqual(len(cells), 6)
        total = sum(c.area_m2 for c in cells)
        self.assertAlmostEqual(total / fence.area_m2, 1.0, delta=0.02)

    def test_lane_spacing_changes_lane_count(self):
        fence = Geofence(parse_kml(EXAMPLE))
        cell = split_area(fence, 1)[0]
        fine = lane_waypoints_xy(cell, 10.0, 5.0)
        coarse = lane_waypoints_xy(cell, 40.0, 5.0)
        self.assertGreater(len(fine), len(coarse))
        self.assertEqual(len(fine) % 2, 0)


if __name__ == "__main__":
    unittest.main()
