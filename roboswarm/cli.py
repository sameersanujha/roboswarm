"""RoboSwarm mission-file importer and geofence tooling (NIDAR PS1).

CLI:
    python -m roboswarm import-kml mission.kml --out-dir out
    python -m roboswarm plan mission.kml --drones 3 --spacing 25 \
        --altitude 25 --margin 8 --home 12.9705,77.5908 --out-dir out
    python -m roboswarm check mission.kml --point 12.9701,77.5902
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .geo import LatLon, haversine_m
from .geofence import FenceConfig, Geofence
from .kml import KmlError, parse_kml, write_area_kml
from .mission import build_plan, estimate_swath


def _parse_latlon(text: str) -> LatLon:
    parts = text.replace(" ", "").split(",")
    if len(parts) != 2:
        raise argparse.ArgumentTypeError("expected LAT,LON")
    try:
        lat, lon = float(parts[0]), float(parts[1])
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"bad coordinate: {text!r}") from exc
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        raise argparse.ArgumentTypeError(f"coordinate out of range: {text!r}")
    return LatLon(lat, lon)


def _fence_config(args) -> FenceConfig:
    return FenceConfig(
        safety_margin_m=args.margin,
        ceiling_m=args.ceiling,
        floor_m=args.floor,
    )


def _cmd_import(args) -> int:
    area = parse_kml(args.kml)
    fence = Geofence(area, _fence_config(args), home=args.home)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    boundary_path = out_dir / "boundary.kml"
    boundary_path.write_text(write_area_kml(area), encoding="utf-8")
    info = {
        "name": area.name,
        "source": area.source,
        "regions": len(area.polygons),
        "vertices": [len(p.outer) for p in area.polygons],
        "holes": [len(p.holes) for p in area.polygons],
        "area_ha": round(fence.area_ha, 3),
        "centroid": list(area.centroid().as_tuple()),
        "vertex_order": "KML lon,lat accepted; normalised to lat,lon",
    }
    (out_dir / "boundary.json").write_text(json.dumps(info, indent=2), encoding="utf-8")

    print(f"Mission file   : {args.kml}")
    print(f"Name           : {area.name}")
    print(f"Regions        : {len(area.polygons)}")
    print(f"Area           : {fence.area_ha:.3f} ha ({fence.area_m2:,.0f} m2)")
    print(f"Centroid       : {area.centroid().lat:.7f}, {area.centroid().lon:.7f}")
    print(f"Written        : {boundary_path}")
    return 0


def _cmd_plan(args) -> int:
    area = parse_kml(args.kml)
    spacing = args.spacing
    if spacing is None:
        spacing = estimate_swath(args.altitude, args.hfov, args.overlap)
        print(f"Lane spacing   : {spacing:.1f} m (derived from {args.hfov:.0f} deg HFOV, "
              f"{args.overlap * 100:.0f}% overlap at {args.altitude:.0f} m)")
    drone_ids = [f"drone{i + 1}" for i in range(args.drones)]

    plan = build_plan(
        area,
        drone_ids,
        config=_fence_config(args),
        spacing_m=spacing,
        altitude_m=args.altitude,
        home=args.home,
        cells_per_drone=args.cells_per_drone,
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "plan.kml").write_text(plan.to_kml(), encoding="utf-8")
    (out_dir / "plan.json").write_text(plan.to_json(), encoding="utf-8")
    for route in plan.routes:
        (out_dir / f"{route.drone_id}.waypoints").write_text(
            plan.waypoints_file(route), encoding="utf-8"
        )

    summary = plan.summary()
    print(f"Mission        : {area.name}  ({summary['mission_area']['area_ha']} ha)")
    print(f"Fence margin   : {summary['geofence']['safety_margin_m']} m, ceiling "
          f"{summary['geofence']['ceiling_m']} m")
    print(f"Lane spacing   : {spacing:.1f} m at {args.altitude:.0f} m AGL")
    print(f"Cells          : {summary['plan']['planned_cells']} "
          f"({summary['plan']['planned_area_ha']} ha planned)")
    print(f"Coverage       : {summary['plan']['coverage_ratio']:.2f}x")
    for r in summary["routes"]:
        print(
            f"  {r['drone']:<8} cells={r['cells']:<3} area={r['area_ha']:<6} ha "
            f"waypoints={r['waypoints']:<4} lanes={r['lane_km']:.2f} km"
        )
    if plan.warnings:
        print("Warnings:")
        for w in plan.warnings:
            print(f"  ! {w}")
    print(f"Written        : {out_dir}/plan.kml, plan.json, droneN.waypoints")
    return 0


def _cmd_check(args) -> int:
    area = parse_kml(args.kml)
    fence = Geofence(area, _fence_config(args), home=args.home)

    points: list[tuple[LatLon, float | None]] = []
    if args.point:
        points.append((args.point, args.alt))
    if args.track:
        for n, line in enumerate(Path(args.track).read_text(encoding="utf-8").splitlines(), 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.replace("\t", ",").split(",")
            try:
                lat, lon = float(parts[0]), float(parts[1])
                alt = float(parts[2]) if len(parts) > 2 and parts[2].strip() else None
            except (ValueError, IndexError):
                print(f"track line {n}: skipped (expected lat,lon[,alt])", file=sys.stderr)
                continue
            points.append((LatLon(lat, lon), alt))

    if not points:
        print("nothing to check: pass --point or --track", file=sys.stderr)
        return 2

    worst_length = 0.0
    for i, (p, alt) in enumerate(points):
        problems = fence.violations(p, alt)
        clearance = fence.clearance(p)
        if i:
            worst_length += haversine_m(points[i - 1][0], p)
        status = "OK  " if not problems else "FAIL"
        print(f"{status} #{i:<4} {p.lat:.7f},{p.lon:.7f}  clearance {clearance:7.1f} m"
              + (f"  alt {alt:.1f} m" if alt is not None else ""))
        for msg in problems:
            print(f"        - {msg}")
    if len(points) > 1:
        print(f"Track length   : {worst_length:.0f} m over {len(points)} points")
    return 0 if all(not fence.violations(p, a) for p, a in points) else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="roboswarm",
        description="Import a NIDAR mission KML boundary, build a geofence and a "
                    "multi-drone search plan.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument("kml", help="mission boundary KML provided by the organisers")
        p.add_argument("--margin", type=float, default=5.0,
                       help="safety margin inside the boundary, metres (default 5)")
        p.add_argument("--ceiling", type=float, default=30.0,
                       help="maximum altitude, metres AGL (default 30)")
        p.add_argument("--floor", type=float, default=2.0,
                       help="minimum altitude, metres AGL (default 2)")
        p.add_argument("--home", type=_parse_latlon, default=None,
                       help="launch/landing centre as LAT,LON")

    p_import = sub.add_parser("import-kml", help="parse a mission file and re-emit it as GeoJSON-ish JSON + KML")
    common(p_import)
    p_import.add_argument("--out-dir", default="out")
    p_import.set_defaults(func=_cmd_import)

    p_plan = sub.add_parser("plan", help="generate the swarm search plan")
    common(p_plan)
    p_plan.add_argument("--drones", type=int, default=2, help="number of drones (>=2)")
    p_plan.add_argument("--spacing", type=float, default=None,
                        help="lane spacing in metres; derived from --altitude/--hfov/--overlap if omitted")
    p_plan.add_argument("--altitude", type=float, default=25.0, help="search altitude, metres AGL")
    p_plan.add_argument("--hfov", type=float, default=84.0, help="camera horizontal FOV, degrees")
    p_plan.add_argument("--overlap", type=float, default=0.3, help="lane overlap fraction")
    p_plan.add_argument("--cells-per-drone", type=int, default=2)
    p_plan.add_argument("--out-dir", default="out")
    p_plan.set_defaults(func=_cmd_plan)

    p_check = sub.add_parser("check", help="check a point or a telemetry track against the fence")
    common(p_check)
    p_check.add_argument("--point", type=_parse_latlon, default=None)
    p_check.add_argument("--alt", type=float, default=None)
    p_check.add_argument("--track", default=None, help="CSV file of lat,lon[,alt] samples")
    p_check.set_defaults(func=_cmd_check)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except KmlError as exc:
        print(f"KML error: {exc}", file=sys.stderr)
        return 2
    except (ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
