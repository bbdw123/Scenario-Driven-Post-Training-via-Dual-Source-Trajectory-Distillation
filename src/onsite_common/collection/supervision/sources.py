"""Load unmodified, hash-pinned official source with isolated helper imports."""
from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import sys
from contextlib import contextmanager
from pathlib import Path

MANIFEST = "protocol/manifests/collection/official_annotation_sources_v1.json"


def verify_sources(root):
    root = Path(root).resolve()
    manifest = json.loads((root / MANIFEST).read_text())
    for item in manifest["files"].values():
        path = (root / item["path"]).resolve()
        path.relative_to(root)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != item["sha256"]:
            raise ValueError("official annotation source SHA mismatch: " + str(path))
    return manifest


def load_module_file(path, alias):
    spec = importlib.util.spec_from_file_location(alias, str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@contextmanager
def _helper(name, module):
    previous = sys.modules.get(name)
    sys.modules[name] = module
    try:
        yield
    finally:
        if previous is None:
            del sys.modules[name]
        else:
            sys.modules[name] = previous


def load_official(root, kind):
    root = Path(root)
    manifest = verify_sources(root)
    paths = {k: root / v["path"] for k, v in manifest["files"].items()}
    if kind == "collector":
        helper = load_module_file(paths["collector_utils"], "_onsite_b2d_utils")
        with _helper("utils", helper):
            module = load_module_file(paths["collector"], "_onsite_b2d_collector")
    elif kind == "prepare":
        helper = load_module_file(paths["visibility"], "_onsite_b2d_visibility")
        with _helper("vis_utils", helper):
            module = load_module_file(paths["prepare"], "_onsite_b2d_prepare")
    else:
        raise ValueError("unknown official annotation component: " + kind)
    return module, helper


def name_mapping(root):
    manifest = verify_sources(root)
    path = Path(root) / manifest["files"]["native_config"]["path"]
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == "NameMapping" for t in node.targets):
            return ast.literal_eval(node.value)
    raise ValueError("pinned native config lacks literal NameMapping")
