"""Stable B2D route identity parsing from authoritative route XML."""
from __future__ import annotations
from dataclasses import dataclass, asdict
from pathlib import Path
import xml.etree.ElementTree as ET
import re

@dataclass(frozen=True)
class RouteIdentity:
    route_id: str
    scenario_family: str
    town: str
    weather: str | None = None


def _family(node: ET.Element) -> str:
    for key in ("scenario_family", "scenario", "scenario_type", "name"):
        value = node.attrib.get(key)
        if value:
            return value
    # B2D route ids conventionally encode family in route attribute or child
    for child in node.iter():
        for key in ("scenario", "scenario_type", "scenario_family", "type"):
            value = child.attrib.get(key)
            if value:
                return value
    raise ValueError(f"route {node.attrib.get('id','?')} has no scenario family")


def parse_route_xml(path: str | Path) -> list[RouteIdentity]:
    root = ET.parse(path).getroot()
    out: list[RouteIdentity] = []
    seen: set[str] = set()
    for node in root.findall('.//route'):
        rid = node.attrib.get('id') or node.attrib.get('route_id')
        if not rid or rid in seen:
            raise ValueError(f"missing or duplicate route id: {rid!r}")
        town = node.attrib.get('town') or node.attrib.get('town_id')
        if not town:
            wp = node.find('.//waypoint')
            town = wp.attrib.get('town') if wp is not None else None
        if not town:
            raise ValueError(f"route {rid} has no town")
        out.append(RouteIdentity(rid, _family(node), town, node.attrib.get('weather')))
        seen.add(rid)
    if not out:
        raise ValueError(f"no route elements in {path}")
    return out


def inventory(routes: list[RouteIdentity]) -> dict:
    families: dict[str, list[dict]] = {}
    for route in routes:
        families.setdefault(route.scenario_family, []).append(asdict(route))
    return {"total_routes": len(routes), "family_count": len(families),
            "family_route_counts": {k: len(v) for k, v in sorted(families.items())},
            "families": {k: sorted(v, key=lambda x: x['route_id']) for k, v in sorted(families.items())}}
