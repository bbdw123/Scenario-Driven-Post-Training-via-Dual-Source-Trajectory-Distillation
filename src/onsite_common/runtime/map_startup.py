"""Load and verify the exact official CARLA map before starting an evaluator."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Optional

from src.onsite_common.data_contract.raw.map_assets import (require_official_map_name, require_route_map_asset, canonical_map_asset)
from src.onsite_common.evaluation.official_inputs import _installed_xodr


def _map_request(root: Path, asset: str, town: str, route_id: Optional[str]):
    if require_official_map_name(asset) != town:
        raise ValueError("map asset and route Town differ")
    if not asset.startswith("/Game/"):
        raise ValueError("expected CARLA map asset must be an absolute /Game path")
    if route_id is not None:
        require_route_map_asset(root, asset, town, route_id)
    elif canonical_map_asset(asset).startswith("/Game/Carla/"):
        raise ValueError("native CARLA map requires its exact official B route pin")
    source = _installed_xodr(root, asset, town)
    return hashlib.sha256(source.read_bytes()).hexdigest()


def verify_loaded_map(world, root: Path, asset: str, town: str, *,
                      route_id: Optional[str] = None,
                      expected_sha256: Optional[str] = None) -> dict:
    """Verify an already loaded CARLA world against the pinned map asset.

    This is the shared validation path for the initial runtime and for an
    episode-boundary map switch. It never starts or stops CARLA and never
    accepts a Town suffix or a map with matching geometry but a different
    official asset namespace.
    """
    expected_sha = _map_request(Path(root), asset, town, route_id)
    if expected_sha256 is not None and expected_sha256 != expected_sha:
        raise ValueError("requested map identity differs from installed official map")
    loaded = world.get_map() if callable(getattr(world, "get_map", None)) else None
    if loaded is None:
        raise ValueError("CARLA loaded world map API unavailable")
    expected_name = asset[len("/Game/"):]
    loaded_name = getattr(loaded, "name", None)
    require_official_map_name(loaded_name)
    if loaded_name not in (expected_name, asset):
        raise ValueError("CARLA loaded the wrong map: expected={} observed={}".format(
            expected_name, loaded_name))
    opendrive = loaded.to_opendrive() if callable(getattr(loaded, "to_opendrive", None)) else None
    if not isinstance(opendrive, str) or not opendrive:
        raise ValueError("CARLA loaded map OpenDRIVE API unavailable")
    actual_sha = hashlib.sha256(opendrive.encode("utf-8")).hexdigest()
    if actual_sha != expected_sha:
        raise ValueError("CARLA loaded OpenDRIVE differs from installed official map: "
                         "expected={} observed={}".format(expected_sha, actual_sha))
    return {"schema_version": "map_startup_v1", "requested_asset": asset,
            "loaded_map_name": loaded_name, "opendrive_sha256": actual_sha,
            "route_id": route_id}


def load_and_verify_map(client, root: Path, asset: str, town: str, *,
                        route_id: Optional[str] = None) -> dict:
    expected_sha = _map_request(Path(root), asset, town, route_id)
    initial = client.get_world().get_map()
    if initial.name != asset and initial.name != asset[len("/Game/"):]:
        raise ValueError("CARLA initial wrong map: expected={} observed={}".format(asset, initial.name))
    initial_sha = hashlib.sha256(initial.to_opendrive().encode("utf-8")).hexdigest()
    if initial_sha != expected_sha:
        raise ValueError("CARLA initial OpenDRIVE differs from installed official map")
    world = client.load_world(asset, reset_settings=False)
    return verify_loaded_map(world, root, asset, town, route_id=route_id,
                             expected_sha256=expected_sha)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--asset", required=True)
    parser.add_argument("--town", required=True)
    parser.add_argument("--route-id", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if require_official_map_name(args.asset) != args.town:
        raise ValueError("map asset and route Town differ")
    require_route_map_asset(args.root, args.asset, args.town, args.route_id)
    _installed_xodr(args.root, args.asset, args.town)
    import carla
    client = carla.Client("127.0.0.1", args.port)
    client.set_timeout(180.0)
    report = load_and_verify_map(client, args.root, args.asset, args.town, route_id=args.route_id)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n",
                           encoding="utf-8")
    print("official_map_startup=PASS", report)


if __name__ == "__main__":
    raise SystemExit(main())
