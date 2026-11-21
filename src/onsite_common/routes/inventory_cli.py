"""Build an auditable B2D220 inventory and split from the official route XML."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.onsite_common.configuration.project import ProjectConfig
from src.onsite_common.routes import (
    ALGORITHM_VERSION,
    assign_311,
    inventory,
    parse_route_xml,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xml", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[3],
        help="Root containing the canonical protocol/configs/project.yaml",
    )
    args = parser.parse_args()
    project = ProjectConfig.load(args.project_root)
    routes = parse_route_xml(args.xml)
    route_inventory = inventory(routes)
    if (route_inventory["total_routes"] != 220
            or route_inventory["family_count"] != 44
            or set(route_inventory["family_route_counts"].values()) != {5}):
        raise ValueError("expected B2D220: 220 routes, 44 families, five each")
    seed = project.project_seed
    split = [
        {
            "family": family,
            "assignments": assign_311([row["route_id"] for row in rows], family, seed),
        }
        for family, rows in route_inventory["families"].items()
    ]
    record = next(row for row in project.config_records() if row["name"] == "project")
    result = {
        "schema_version": "shared_b2d220_split_v1",
        "dataset": "b2d220",
        "project_seed": seed,
        "project_config_sha256": record["sha256"],
        "algorithm_version": ALGORITHM_VERSION,
        "inventory": route_inventory,
        "families": split,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
