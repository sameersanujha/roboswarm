"""RoboSwarm mission-file importer, geofence and swarm search planner.

Built for NIDAR 2026-27 Problem Statement 1 (NIDAR RescueSwarm):
the organisers hand over a KML boundary at setup time, the system must turn
it into a geofence that no drone may cross and into per-drone search lanes,
all within the 5-minute setup window and with no external network.
"""

from .geo import LatLon, haversine_m
from .geofence import FenceConfig, FenceMonitor, Geofence, GuardVerdict
from .kml import KmlError, MissionArea, parse_kml, write_area_kml
from .mission import DroneRoute, SearchPlan, build_plan, estimate_swath

__all__ = [
    "LatLon",
    "haversine_m",
    "FenceConfig",
    "FenceMonitor",
    "Geofence",
    "GuardVerdict",
    "KmlError",
    "MissionArea",
    "parse_kml",
    "write_area_kml",
    "DroneRoute",
    "SearchPlan",
    "build_plan",
    "estimate_swath",
]

__version__ = "1.0.0"
