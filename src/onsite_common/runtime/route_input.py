"""Validate selected B-route input against the pinned official runtime."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

from src.onsite_common.data_contract.raw.map_assets import require_official_map_name, official_route_map


OFFICIAL_B_XML = Path(
    "third_party/official/competition/onsite-train-test-integration/leaderboard/data/partB.xml"
)
SPEC_PATH = Path("protocol/manifests/sources/official_b_runtime.json")


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def official_b_spec(root: Path) -> dict:
    root = Path(root).resolve()
    spec = json.loads((root / SPEC_PATH).read_text(encoding="utf-8"))
    if spec.get("schema_version") != "official_b_runtime_v1":
        raise ValueError("unsupported official B runtime manifest")
    source = root / OFFICIAL_B_XML
    if _sha(source) != spec["part_b_xml_sha256"]:
        raise ValueError("official B XML differs from the pinned upstream source")
    official_checkout = source.parent.parent.parent
    for relative, digest in spec["official_scenarios_sha256"].items():
        if _sha(official_checkout / relative) != digest:
            raise ValueError("official B scenario source differs from pinned upstream: " + relative)
    return spec


def _official_route(source_xml: Path, route_id: str) -> ET.Element:
    matches = [
        node for node in ET.parse(source_xml).getroot().findall("route")
        if node.get("id") == str(route_id)
    ]
    if len(matches) != 1:
        raise ValueError("selected and official XML must identify exactly one route")
    return matches[0]


def _verify_pinned_source(root: Path | None, source_xml: Path) -> dict | None:
    if root is None:
        return None
    root = Path(root).resolve()
    if source_xml.resolve() != (root / OFFICIAL_B_XML).resolve():
        return None
    return official_b_spec(root)


def validate_selected_route(
    selected_xml: Path,
    source_xml: Path,
    route_id: str,
    *,
    root: Path | None = None,
) -> None:
    """Require a separate selected XML whose route is byte-equivalent in XML semantics."""
    selected_xml, source_xml = Path(selected_xml), Path(source_xml)
    if selected_xml.is_symlink() or selected_xml.resolve() == source_xml.resolve():
        raise ValueError("selected route must be a separate ordinary XML file")
    _verify_pinned_source(root, source_xml)
    selected_root = ET.parse(selected_xml).getroot()
    selected = list(selected_root)
    if selected_root.tag != "routes" or len(selected) != 1 or selected[0].tag != "route":
        raise ValueError("selected and official XML must identify exactly one route")
    official = _official_route(source_xml, route_id)
    if ET.tostring(selected[0]) != ET.tostring(official):
        raise ValueError("selected route differs from the original official route")


def prepare_selected_route(
    selected_xml: Path,
    source_xml: Path,
    route_id: str,
    root: Path,
    map_asset: str,
    report_path: Path,
) -> dict:
    """Validate and record the exact unchanged official route."""
    selected_xml, source_xml, root = (
        Path(selected_xml), Path(source_xml), Path(root).resolve()
    )
    require_official_map_name(map_asset)
    official_b_spec(root)
    official_source = (root / OFFICIAL_B_XML).resolve()
    if source_xml.resolve() != official_source:
        raise ValueError("route source must be the pinned official B XML")
    validate_selected_route(selected_xml, source_xml, route_id, root=root)
    pin = official_route_map(root, route_id)
    town = pin["town"]
    if _official_route(source_xml, route_id).get("town") != town:
        raise ValueError("official B route Town differs from competition map manifest")
    expected_asset = pin["asset"]
    if map_asset != expected_asset:
        raise ValueError(
            "route map asset mismatch: expected {}, got {}".format(expected_asset, map_asset)
        )
    source_sha, selected_input_sha = _sha(source_xml), _sha(selected_xml)
    report = {
        "schema_version": "official_route_input_v1",
        "route_id": str(route_id),
        "source_xml_sha256": source_sha,
        "selected_input_sha256": selected_input_sha,
        "effective_xml_sha256": _sha(selected_xml),
        "map_asset": map_asset,
        "town": town,
        "xodr_sha256": pin["xodr_sha256"],
        "route_alignment": "official_exact",
        "runtime_manifest_sha256": _sha(root / SPEC_PATH),
    }
    report_path = Path(report_path)
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report
