"""Acquire only pinned, small public evidence; never import upstream code."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

B2D = "7ec25d1c9f7522d923ce5f3420986cef1cb2d956"
ZOO = "498c1f799dd90faf840dedb3f0d3234ec2e567db"
ARGUS = "b7b7e855b7607a26e99705c20a9db2027bfcf2c7"
EXPERT = "97e6acc111aad096608142120c0defe3d8bc7bdc"
EXTERNAL = Path("data/external/b2d_failure_evidence")
SOURCES = {
    "official_v004": ("Thinklab-SJTU/Bench2Drive", B2D, "A", "b2d_0.0.4"),
    "b2dzoo_legacy": ("Thinklab-SJTU/Bench2DriveZoo", ZOO, "B", "legacy_b2d220"),
    "argus": ("Argus4ADS/Argus", ARGUS, "C", "argus_paper_b2d220"),
    "expert_calibration": (
        "lloitesa013/bench2drive-failure-taxonomy",
        EXPERT,
        "D",
        "community_legacy_b2d220",
    ),
}


def git(repo: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()


def write_snapshot(path: Path, content: bytes) -> None:
    if path.exists():
        if path.read_bytes() != content:
            raise ValueError("pinned snapshot differs: " + str(path))
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)


def acquire(root: Path) -> dict:
    base = root / EXTERNAL
    registry = {
        "schema_version": "public_b2d_failure_prior_v1",
        "evaluator_namespace": "multi_source_evidence_only",
        "generator_version": "public_evidence_parser_v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "sources": {},
        "files": [],
    }
    for source, (repo, commit, level, protocol) in SOURCES.items():
        registry["sources"][source] = dict(
            repository="https://github.com/" + repo,
            commit=commit,
            evidence_level=level,
            protocol=protocol,
        )
        (base / source).mkdir(parents=True, exist_ok=True)
    (base / "metadata").mkdir(exist_ok=True)

    def record(source: str, path: Path, upstream: str, acquisition: str) -> None:
        repo, commit, _, _ = SOURCES[source]
        registry["files"].append(
            dict(
                source=source,
                path=str(path.relative_to(root)),
                upstream_path=upstream,
                url=f"https://github.com/{repo}/blob/{commit}/{upstream}",
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                size_bytes=path.stat().st_size,
                acquisition=acquisition,
            )
        )

    for source, upstream, local in [
        ("official_v004", "docs/v004_update.md", "v004_update.md"),
        ("official_v004", "tools/ability_benchmark.py", "ability_benchmark.py"),
        ("b2dzoo_legacy", "analysis/UniAD-Base.json", "UniAD-Base.json"),
        ("b2dzoo_legacy", "analysis/VAD.json", "VAD.json"),
        ("b2dzoo_legacy", "analysis/analysis.md", "analysis.md"),
        ("b2dzoo_legacy", "README.md", "README.md"),
        ("argus", "README.md", "README.md"),
    ]:
        repo, commit, _, _ = SOURCES[source]
        url = f"https://raw.githubusercontent.com/{repo}/{commit}/{upstream}"
        with urllib.request.urlopen(url, timeout=60) as response:
            content = response.read(8 * 1024 * 1024 + 1)
        if len(content) > 8 * 1024 * 1024:
            raise ValueError("evidence file exceeds 8 MiB budget: " + url)
        path = base / source / local
        write_snapshot(path, content)
        record(source, path, upstream, "download_pinned_raw")
    # Existing official XML is already on the server; snapshot the exact Git blob.
    upstream = "leaderboard/data/bench2drive220.xml"
    content = subprocess.check_output(
        ["git", "-C", str(root / "third_party" / "upstream" / "Bench2Drive"), "show", B2D + ":" + upstream]
    )
    path = base / "metadata" / "legacy_bench2drive220.xml"
    write_snapshot(path, content)
    record("official_v004", path, upstream, "existing_local_git_blob_no_download")
    paper_url = "https://arxiv.org/html/2511.09032v1"
    paper = base / "argus" / "paper_2511.09032v1.html"
    if not paper.exists():
        with urllib.request.urlopen(paper_url, timeout=60) as response:
            content = response.read(8 * 1024 * 1024 + 1)
        if len(content) > 8 * 1024 * 1024:
            raise ValueError("paper exceeds evidence budget")
        write_snapshot(paper, content)
    registry["files"].append(
        dict(
            source="argus",
            path=str(paper.relative_to(root)),
            upstream_path="arxiv:2511.09032v1",
            url=paper_url,
            sha256=hashlib.sha256(paper.read_bytes()).hexdigest(),
            size_bytes=paper.stat().st_size,
            acquisition="versioned_paper_html",
            source_version="2511.09032v1",
        )
    )
    repo = base / "expert_calibration" / "repository"
    if not repo.exists():
        subprocess.run(["git", "init", str(repo)], check=True)
        git(
            repo,
            "remote",
            "add",
            "origin",
            "https://github.com/" + SOURCES["expert_calibration"][0] + ".git",
        )
        git(repo, "fetch", "--depth", "1", "origin", EXPERT)
        git(repo, "checkout", "--detach", "FETCH_HEAD")
    if git(repo, "rev-parse", "HEAD") != EXPERT:
        raise ValueError("community checkout differs from pinned revision")
    for rel in git(repo, "ls-tree", "-r", "--name-only", "HEAD").splitlines():
        if rel.startswith("results/") or rel in (
            "README.md",
            "MANIFEST.md",
            "CLAIMS.md",
            "LICENSE",
            "CHANGELOG.md",
            "REPRODUCE.md",
        ):
            record("expert_calibration", repo / rel, rel, "shallow_clone_pinned")
    registry["download_scope"] = (
        "small text/JSON/source repository only; no sensor payload/checkpoint/CARLA"
    )
    registry["registered_bytes"] = sum(x["size_bytes"] for x in registry["files"])
    out = base / "metadata" / "source_registry.json"
    out.write_text(json.dumps(registry, ensure_ascii=False, indent=2) + "\n")
    return registry


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    result = acquire(args.root.resolve())
    print(
        json.dumps(
            {
                "files": len(result["files"]),
                "registered_bytes": result["registered_bytes"],
            },
            indent=2,
        )
    )
