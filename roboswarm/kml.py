"""KML import / export for mission boundaries.

The organiser file (NIDAR PS1 section 3) arrives as a KML placemark holding
one or more Polygons.  We accept:

* plain ``<Polygon>`` and ``<MultiGeometry>`` placemarks,
* inner boundaries (holes),
* coordinates separated by any whitespace, with or without altitude,
* files with or without the KML namespace (Google Earth, QGIS, mymaps),
* several placemarks - each becomes a separate region of the mission area.

Read-only extraction: nothing is ever fetched from the network.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

from .geo import LatLon, Polygon


class KmlError(ValueError):
    """Raised when a KML file contains no usable mission boundary."""


def _localname(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _children(elem: ET.Element, name: str) -> list[ET.Element]:
    return [c for c in elem.iter() if _localname(c.tag) == name]


def _text(elem: ET.Element | None) -> str:
    if elem is None or elem.text is None:
        return ""
    return elem.text.strip()


def parse_coordinates(text: str) -> list[LatLon]:
    """Parse a KML <coordinates> blob (``lon,lat[,alt]`` tuples)."""
    pts: list[LatLon] = []
    for chunk in text.replace("\n", " ").replace("\t", " ").split():
        if not chunk:
            continue
        parts = chunk.split(",")
        if len(parts) < 2:
            raise KmlError(f"malformed KML coordinate tuple: {chunk!r}")
        lon = float(parts[0])
        lat = float(parts[1])
        if not (-90.0 <= lat <= 90.0):
            raise KmlError(f"latitude out of range in {chunk!r} (expect lon,lat order)")
        pts.append(LatLon(lat=lat, lon=lon))
    return _dedupe_closing(pts)


def _dedupe_closing(ring: list[LatLon]) -> list[LatLon]:
    """KML requires the first vertex to be repeated; our rings stay open."""
    if len(ring) > 1 and ring[0] == ring[-1]:
        ring = ring[:-1]
    return ring


def _parse_polygon(poly_el: ET.Element) -> Polygon:
    outer_el = next(
        (c for c in poly_el.iter() if _localname(c.tag) == "outerBoundaryIs"), None
    )
    if outer_el is None:
        raise KmlError("Polygon without outerBoundaryIs")
    coords_el = next(
        (c for c in outer_el.iter() if _localname(c.tag) == "coordinates"), None
    )
    outer = parse_coordinates(_text(coords_el))
    if len(outer) < 3:
        raise KmlError("boundary ring has fewer than 3 vertices")

    holes: list[list[LatLon]] = []
    for inner_el in [c for c in poly_el.iter() if _localname(c.tag) == "innerBoundaryIs"]:
        c_el = next((c for c in inner_el.iter() if _localname(c.tag) == "coordinates"), None)
        hole = parse_coordinates(_text(c_el))
        if len(hole) >= 3:
            holes.append(hole)

    alt_el = next((c for c in poly_el.iter() if _localname(c.tag) == "altitudeMode"), None)
    altitude = None
    if _text(alt_el) and _text(alt_el).lower() in {"absolute", "relativeToGround"}:
        altitude = None  # altitude lives per-vertex for these modes; not needed here
    return Polygon(outer=outer, holes=holes, altitude=altitude)


@dataclass
class MissionArea:
    """One or more allowed regions - the organiser's flight boundary."""

    polygons: list[Polygon]
    name: str = "mission-area"
    source: str | None = None

    @property
    def primary(self) -> Polygon:
        return self.polygons[0]

    def rings_latlon(self) -> list[list[LatLon]]:
        return [p.outer for p in self.polygons]

    def centroid(self) -> LatLon:
        return self.primary.centroid()


def parse_kml(source: str | Path) -> MissionArea:
    """Parse a KML file (or KML string) into a MissionArea."""
    text = source if isinstance(source, str) and "<" in source else None
    path: Path | None = None
    if text is None:
        path = Path(source)
        text = path.read_text(encoding="utf-8", errors="replace")

    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:  # pragma: no cover - defensive
        raise KmlError(f"not valid XML: {exc}") from exc

    polygons = [_parse_polygon(el) for el in _children(root, "Polygon")]
    polygons = [p for p in polygons if len(p.outer) >= 3]
    if not polygons:
        raise KmlError(
            "no <Polygon> found - the mission file must contain a boundary "
            "polygon (a Placemark LineString is not a boundary)"
        )

    name = "mission-area"
    doc_name = next((c for c in _children(root, "Document")), None)
    nm = next((c for c in doc_name if _localname(c.tag) == "name"), None) if doc_name is not None else None
    if _text(nm):
        name = _text(nm).strip()
    else:
        pm = next((c for c in root.iter() if _localname(c.tag) == "Placemark"), None)
        if pm is not None:
            pm_name = next((c for c in pm if _localname(c.tag) == "name"), None)
            if _text(pm_name):
                name = _text(pm_name).strip()

    return MissionArea(
        polygons=polygons, name=name, source=str(path) if path else "string"
    )


# --------------------------------------------------------------------------
# Writers
# --------------------------------------------------------------------------

_STYLES = {
    "boundary": {"line": "ff0000ff", "width": 3, "fill": "00000000"},
    "cell": {"line": "ff00a5ff", "width": 2, "fill": "00000000"},
    "safety": {"line": "ff00c8ff", "width": 2, "fill": "00000000"},
    "home": {"line": "ff00ff00", "width": 2, "fill": "4000ff00"},
    "drone1": {"line": "ffff0000", "width": 4, "fill": "00000000"},
    "drone2": {"line": "ff00ff00", "width": 4, "fill": "00000000"},
    "drone3": {"line": "ffff00ff", "width": 4, "fill": "00000000"},
    "drone4": {"line": "ffffff00", "width": 4, "fill": "00000000"},
    "drone5": {"line": "ff00ffff", "width": 4, "fill": "00000000"},
    "drone6": {"line": "ff8000ff", "width": 4, "fill": "00000000"},
}


class _KmlWriter:
    def __init__(self, document_name: str) -> None:
        self.doc_name = document_name
        self._placemarks: list[str] = []
        self._styles_used: set[str] = set()

    def style(self, key: str) -> str:
        if key not in _STYLES:
            key = "boundary"
        self._styles_used.add(key)
        return f"#{key}"

    def add_polygon(
        self, name: str, rings: list[list[LatLon]], style: str, description: str = ""
    ) -> None:
        if not rings:
            return
        parts = []
        outer = rings[0]
        inner_rings = rings[1:]
        outer_txt = "\n".join(f"          {p}" for p in outer + [outer[0]])
        parts.append(
            "        <outerBoundaryIs>\n          <LinearRing>\n"
            "            <coordinates>\n" + outer_txt + "\n            </coordinates>\n"
            "          </LinearRing>\n        </outerBoundaryIs>"
        )
        for hole in inner_rings:
            hole_txt = "\n".join(f"          {p}" for p in hole + [hole[0]])
            parts.append(
                "        <innerBoundaryIs>\n          <LinearRing>\n"
                "            <coordinates>\n" + hole_txt + "\n            </coordinates>\n"
                "          </LinearRing>\n        </innerBoundaryIs>"
            )
        desc = f"        <description>{_esc(description)}</description>\n" if description else ""
        self._placemarks.append(
            "    <Placemark>\n"
            f"      <name>{_esc(name)}</name>\n"
            f"{desc}"
            f"      <styleUrl>{self.style(style)}</styleUrl>\n"
            "      <Polygon>\n"
            "        <tessellate>1</tessellate>\n"
            "        <altitudeMode>clampToGround</altitudeMode>\n"
            + "\n".join(parts)
            + "\n      </Polygon>\n    </Placemark>\n"
        )

    def add_path(
        self,
        name: str,
        points: list[LatLon],
        style: str,
        altitude: float | None = None,
        description: str = "",
    ) -> None:
        if len(points) < 2:
            return
        alt_part = "" if altitude is None else f",{altitude:.1f}"
        coords = "\n".join(f"          {p.lon:.8f},{p.lat:.8f}{alt_part}" for p in points)
        desc = f"      <description>{_esc(description)}</description>\n" if description else ""
        self._placemarks.append(
            "    <Placemark>\n"
            f"      <name>{_esc(name)}</name>\n"
            f"{desc}"
            f"      <styleUrl>{self.style(style)}</styleUrl>\n"
            "      <LineString>\n"
            "        <tessellate>1</tessellate>\n"
            "        <altitudeMode>clampToGround</altitudeMode>\n"
            "        <coordinates>\n" + coords + "\n        </coordinates>\n"
            "      </LineString>\n    </Placemark>\n"
        )

    def add_point(self, name: str, p: LatLon, style: str, description: str = "") -> None:
        desc = f"      <description>{_esc(description)}</description>\n" if description else ""
        self._placemarks.append(
            "    <Placemark>\n"
            f"      <name>{_esc(name)}</name>\n"
            f"{desc}"
            f"      <styleUrl>{self.style(style)}</styleUrl>\n"
            "      <Point>\n"
            "        <coordinates>"
            f"{p.lon:.8f},{p.lat:.8f},0"
            "</coordinates>\n"
            "      </Point>\n    </Placemark>\n"
        )

    def render(self) -> str:
        style_block = "".join(
            f'    <Style id="{key}">\n'
            f'      <LineStyle><color>{val["line"]}</color><width>{val["width"]}</width></LineStyle>\n'
            f'      <PolyStyle><color>{val["fill"]}</color></PolyStyle>\n'
            f"    </Style>\n"
            for key, val in _STYLES.items()
            if key in self._styles_used
        )
        return (
            '<?xml version="1.0" encoding="UTF-8"?>\n'
            '<kml xmlns="http://www.opengis.net/kml/2.2">\n'
            "  <Document>\n"
            f"    <name>{_esc(self.doc_name)}</name>\n"
            f"{style_block}"
            + "".join(self._placemarks)
            + "  </Document>\n</kml>\n"
        )


def _esc(text: str) -> str:
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def write_kml(document_name: str, build) -> str:
    """Build a KML document by calling ``build(writer)``."""
    writer = _KmlWriter(document_name)
    build(writer)
    return writer.render()


def write_area_kml(area: MissionArea, document_name: str | None = None) -> str:
    def build(w: _KmlWriter) -> None:
        for i, poly in enumerate(area.polygons, start=1):
            rings = [poly.outer, *poly.holes]
            label = area.name if len(area.polygons) == 1 else f"{area.name} region {i}"
            w.add_polygon(label, rings, "boundary", "Allowed flight boundary")

    return write_kml(document_name or f"{area.name} (boundary)", build)
