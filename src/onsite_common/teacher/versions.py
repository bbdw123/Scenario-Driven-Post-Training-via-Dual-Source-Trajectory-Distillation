"""The single active Teacher bundle and its pinned source assets.

The selected Teacher version owns its controller, shadow adapter, candidate
producer and diagnostic scorer. Their separate source identities remain in run
provenance; a proxy score or route-derived control is never a formal label.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

ROOT = Path(__file__).resolve().parents[3]
UPSTREAM_COMMIT = "72f39a63423a5edef6904b1487e0360a64bcf445"
UPSTREAM_AGENT_SHA256 = "2ce0db5e56a9c7824d05b21657aa84eb8097699eedecbd792632f82bbf35a1b1"
V4_AGENT_SHA256 = "e4c6249775df025d1762b329efc43a9eeb567909523cb43110178706478f2594"
V4_CONTROL_BACKEND_VERSION = "teacher_v4_multimodal"
V5_AGENT_SHA256 = "21b2171d9521df798eba425801def24c68527fe24391a8f8fe4281095a3e9b7d"
V5_CONTROL_BACKEND_VERSION = "teacher_v5_pdm_lite"
V5_TAKEOVER_SHA256 = "7642addd829b042ad9548337ccf068ba2f33bd5c34e8619c2be5b8b1bd62af7e"
DEFAULT_TEACHER_VERSION = "teacher_v4_multimodal"

DEFAULT_TEACHER_ROUTE_PROFILE_MANIFEST = "protocol/manifests/teacher_route_profiles_v1.json"


def _load_route_profile_manifest(root: Path) -> tuple[Path, dict, str]:
    """Load the explicit route-to-Teacher policy and pin its bytes."""
    project = Path(root).resolve()
    path = project / DEFAULT_TEACHER_ROUTE_PROFILE_MANIFEST
    if not path.is_file() or path.is_symlink():
        raise FileNotFoundError("Teacher route profile manifest missing or linked: {}".format(path))
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != "teacher_route_profiles_v1":
        raise ValueError("unsupported Teacher route profile manifest schema")
    default = payload.get("default_teacher_version")
    routes = payload.get("routes")
    if not isinstance(default, str) or not default or not isinstance(routes, dict):
        raise ValueError("Teacher route profile manifest requires default and routes")
    for route_id, entry in routes.items():
        if not isinstance(route_id, str) or not route_id:
            raise ValueError("Teacher route profile IDs must be nonempty strings")
        if not isinstance(entry, dict) or set(entry) != {"teacher_version", "profile_name"}:
            raise ValueError("Teacher route profile entry must contain teacher_version/profile_name")
        if (not isinstance(entry["teacher_version"], str) or not entry["teacher_version"]
                or not isinstance(entry["profile_name"], str) or not entry["profile_name"]):
            raise ValueError("Teacher route profile values must be nonempty strings")
    get_teacher_version(default)
    for entry in routes.values():
        get_teacher_version(entry["teacher_version"])
    return path, payload, _sha256(path)


def resolve_teacher_for_route(route_id: str, *, requested: Optional[str] = None,
                              root: Optional[Path] = None) -> tuple[str, dict]:
    """Resolve one route without scattering scene-specific branches in control code.

    An explicit CLI version wins and is recorded as such.  Otherwise the signed
    project manifest selects a route entry or its explicit default.  The returned
    selection record is written into the experiment config alongside the Teacher
    source SHA, so a later run can reproduce the exact policy decision.
    """
    if not isinstance(route_id, str) or not route_id:
        raise ValueError("route_id must be a nonempty string")
    project = Path(root or ROOT).resolve()
    manifest, payload, manifest_sha = _load_route_profile_manifest(project)
    routes = payload["routes"]
    if requested is not None:
        if not isinstance(requested, str) or not requested:
            raise ValueError("requested Teacher version must be nonempty")
        version = requested
        source = "explicit_cli"
        profile_name = None
    else:
        entry = routes.get(route_id)
        if entry is None:
            version = payload["default_teacher_version"]
            source = "manifest_default"
            profile_name = "default"
        else:
            version = entry["teacher_version"]
            source = "manifest_route"
            profile_name = entry["profile_name"]
    get_teacher_version(version)
    return version, {
        "schema_version": "teacher_route_selection_v1",
        "route_id": route_id,
        "teacher_version": version,
        "profile_name": profile_name,
        "selection_source": source,
        "manifest": DEFAULT_TEACHER_ROUTE_PROFILE_MANIFEST,
        "manifest_sha256": manifest_sha,
    }



def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _require_sha(path: Path, expected: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(path)
    actual = _sha256(path)
    if actual != expected:
        raise ValueError("Teacher asset SHA-256 mismatch: {} expected {} got {}".format(
            path, expected, actual))


def load_entrypoint(entrypoint: str) -> Any:
    module_name, separator, symbol = entrypoint.partition(":")
    if not separator or not module_name or not symbol:
        raise ValueError("Teacher entrypoint must be module:symbol: {}".format(entrypoint))
    return getattr(importlib.import_module(module_name), symbol)


@dataclass(frozen=True)
class TeacherVersionRegistration:
    version: str
    source_relative: str
    source_sha256: str
    agent_config: str
    environment: Dict[str, str]
    generator_version: str
    control_agent_relative: str
    shadow_agent_relative: str
    shadow_adapter_entrypoint: str
    scenario_bridge_entrypoint: str
    takeover_config_entrypoint: str
    takeover_machine_entrypoint: str
    takeover_relative: str
    takeover_sha256: str
    bundle_manifest_relative: str
    upstream_repo_relative: str
    upstream_agent_relative: str
    upstream_agent_sha256: str
    upstream_commit: str
    control_backend_version: str
    candidate_generator_entrypoint: Optional[str]
    candidate_config_type_entrypoint: Optional[str]
    candidate_config_relative: Optional[str]
    scorer_entrypoint: Optional[str]
    scorer_config_type_entrypoint: Optional[str]
    scorer_namespace: Optional[str]
    scorer_version: Optional[str]

    def validate_candidate_config(self, root: Path) -> None:
        if not any((self.candidate_config_relative, self.candidate_config_type_entrypoint, self.scorer_config_type_entrypoint)):
            return
        if not all((self.candidate_config_relative, self.candidate_config_type_entrypoint,
                    self.scorer_config_type_entrypoint)):
            raise RuntimeError("Teacher {} has no candidate/scorer contract".format(self.version))
        config_path = Path(root) / self.candidate_config_relative
        load_entrypoint(self.candidate_config_type_entrypoint).load_yaml(config_path)
        load_entrypoint(self.scorer_config_type_entrypoint).load_yaml(config_path)

    def create_generator(self, root: Optional[Path] = None) -> Any:
        if not all((self.candidate_config_relative, self.candidate_config_type_entrypoint,
                    self.candidate_generator_entrypoint)):
            raise RuntimeError("Teacher {} has no candidate generator".format(self.version))
        config_path = Path(root or ROOT) / self.candidate_config_relative
        config = load_entrypoint(self.candidate_config_type_entrypoint).load_yaml(config_path)
        generator = load_entrypoint(self.candidate_generator_entrypoint)(config)
        if generator.name != self.version:
            raise ValueError("Teacher candidate generator identity disagrees with selected version")
        return generator

    def create_scorer(self, root: Optional[Path] = None) -> Any:
        if not all((self.candidate_config_relative, self.scorer_config_type_entrypoint,
                    self.scorer_entrypoint, self.scorer_namespace, self.scorer_version)):
            raise RuntimeError("Teacher {} has no scorer".format(self.version))
        config_path = Path(root or ROOT) / self.candidate_config_relative
        config = load_entrypoint(self.scorer_config_type_entrypoint).load_yaml(config_path)
        scorer = load_entrypoint(self.scorer_entrypoint)(config)
        if scorer.namespace != self.scorer_namespace or scorer.version != self.scorer_version:
            raise ValueError("Teacher scorer identity disagrees with selected version")
        return scorer


_UPSTREAM_REPO = "third_party/carla_garage/Bench2Drive"
_UPSTREAM_AGENT = _UPSTREAM_REPO + "/leaderboard/team_code/autopilot.py"
_TEACHERS = {
    "teacher_v4_multimodal": TeacherVersionRegistration(
        version="teacher_v4_multimodal",
        source_relative="third_party/reference/teacher_v4_multimodal/teacher_v4_planner.py",
        source_sha256=V4_AGENT_SHA256,
        agent_config="teacher_v4_multimodal",
        environment={},
        generator_version="teacher_v4_multimodal",
        control_agent_relative="src/onsite_uniad/collection/teacher_agent.py",
        shadow_agent_relative="src/onsite_uniad/collection/shadow_agent.py",
        shadow_adapter_entrypoint="src.onsite_common.teacher.v4.control_backend.shadow:TeacherV4ShadowAdapter",
        scenario_bridge_entrypoint="src.onsite_common.teacher.v4.control_backend.scenario_bridge:install",
        takeover_config_entrypoint="src.onsite_common.teacher.v4.takeover:TakeoverConfig",
        takeover_machine_entrypoint="src.onsite_common.teacher.v4.takeover:TakeoverStateMachine",
        takeover_relative="src/onsite_common/teacher/v4/takeover.py",
        takeover_sha256="37f1a56cb0f49c7f9433664df8fc598e003d674ce0edc9741c412b1f8a012cbd",
        bundle_manifest_relative="third_party/reference/teacher_v4_multimodal/SOURCE_MANIFEST.json",
        upstream_repo_relative=_UPSTREAM_REPO,
        upstream_agent_relative=_UPSTREAM_AGENT,
        upstream_agent_sha256=UPSTREAM_AGENT_SHA256,
        upstream_commit=UPSTREAM_COMMIT,
        control_backend_version=V4_CONTROL_BACKEND_VERSION,
        candidate_generator_entrypoint="src.onsite_common.teacher.v4:TeacherV4Generator",
        candidate_config_type_entrypoint="src.onsite_common.teacher.v4:V4GeneratorConfig",
        candidate_config_relative="protocol/configs/teacher.yaml",
        scorer_entrypoint="src.onsite_common.teacher.v4:TeacherV4Scorer",
        scorer_config_type_entrypoint="src.onsite_common.teacher.v4:V4ScorerConfig",
        scorer_namespace="teacher_candidate_proxy_v4",
        scorer_version="4",
    ),
    "teacher_v5_pdm_lite": TeacherVersionRegistration(
        version="teacher_v5_pdm_lite",
        source_relative="third_party/reference/teacher_v5_pdm_lite/teacher_v5_planner.py",
        source_sha256=V5_AGENT_SHA256,
        agent_config="teacher_v5_pdm_lite",
        environment={},
        generator_version="teacher_v5_pdm_lite",
        control_agent_relative="src/onsite_uniad/collection/shadow_agent.py",
        shadow_agent_relative="src/onsite_uniad/collection/shadow_agent.py",
        shadow_adapter_entrypoint="src.onsite_common.teacher.v5.control_backend.shadow:TeacherV5PdmLiteShadowAdapter",
        scenario_bridge_entrypoint="src.onsite_common.teacher.v5.control_backend.scenario_bridge:install",
        takeover_config_entrypoint="src.onsite_common.teacher.v5.takeover:TakeoverConfig",
        takeover_machine_entrypoint="src.onsite_common.teacher.v5.takeover:TakeoverStateMachine",
        takeover_relative="src/onsite_common/teacher/v5/takeover.py",
        takeover_sha256=V5_TAKEOVER_SHA256,
        bundle_manifest_relative="third_party/reference/teacher_v5_pdm_lite/SOURCE_MANIFEST.json",
        upstream_repo_relative=_UPSTREAM_REPO,
        upstream_agent_relative=_UPSTREAM_AGENT,
        upstream_agent_sha256=UPSTREAM_AGENT_SHA256,
        upstream_commit=UPSTREAM_COMMIT,
        control_backend_version=V5_CONTROL_BACKEND_VERSION,
        candidate_generator_entrypoint=None,
        candidate_config_type_entrypoint=None,
        candidate_config_relative=None,
        scorer_entrypoint=None,
        scorer_config_type_entrypoint=None,
        scorer_namespace=None,
        scorer_version=None,
    ),
}
VERSIONS = tuple(_TEACHERS)


def get_teacher_version(version: str = DEFAULT_TEACHER_VERSION) -> TeacherVersionRegistration:
    try:
        return _TEACHERS[version]
    except KeyError as exc:
        raise ValueError("unknown Teacher version: {}".format(version)) from exc


@dataclass(frozen=True)
class TeacherRuntimeSpec:
    registration: TeacherVersionRegistration
    agent_path: Path
    control_agent_path: Path
    shadow_agent_path: Path

    @property
    def version(self) -> str:
        return self.registration.version

    @property
    def agent_config(self) -> str:
        return self.registration.agent_config

    @property
    def environment(self) -> Dict[str, str]:
        return dict(self.registration.environment)

    @property
    def agent_sha256(self) -> str:
        return self.registration.source_sha256

    @property
    def upstream_commit(self) -> str:
        return self.registration.upstream_commit

    @property
    def generator_version(self) -> str:
        """Bundle identity passed to the runtime stream metadata."""
        return self.registration.generator_version

    @property
    def candidate_generator_version(self) -> Optional[str]:
        return (self.version if self.registration.candidate_generator_entrypoint else None)

    @property
    def control_backend_version(self) -> str:
        return self.registration.control_backend_version

    @property
    def scorer_namespace(self) -> str:
        return self.registration.scorer_namespace

    @property
    def scorer_version(self) -> str:
        return self.registration.scorer_version

    @property
    def shadow_adapter_entrypoint(self) -> str:
        return self.registration.shadow_adapter_entrypoint

    @property
    def scenario_bridge_entrypoint(self) -> str:
        return self.registration.scenario_bridge_entrypoint

    def create_generator(self, root: Optional[Path] = None) -> Any:
        return self.registration.create_generator(root)

    def create_scorer(self, root: Optional[Path] = None) -> Any:
        return self.registration.create_scorer(root)

    def create_takeover(self) -> Tuple[Any, Any]:
        config = load_entrypoint(self.registration.takeover_config_entrypoint)()
        machine = load_entrypoint(self.registration.takeover_machine_entrypoint)(config)
        return config, machine

    def to_dict(self) -> dict:
        return {
            "version": self.version,
            "agent_path": str(self.agent_path),
            "agent_config": self.agent_config,
            "environment": self.environment,
            "agent_sha256": self.agent_sha256,
            "upstream_commit": self.upstream_commit,
            "evaluator_namespace": "b2d_proxy",
            "generator_version": self.generator_version,
            "control_agent_path": str(self.control_agent_path),
            "shadow_agent_path": str(self.shadow_agent_path),
            "shadow_adapter_entrypoint": self.shadow_adapter_entrypoint,
            "scenario_bridge_entrypoint": self.scenario_bridge_entrypoint,
            "takeover_config_entrypoint": self.registration.takeover_config_entrypoint,
            "takeover_machine_entrypoint": self.registration.takeover_machine_entrypoint,
            "takeover_sha256": self.registration.takeover_sha256,
            "control_backend_version": self.control_backend_version,
            "candidate_generator_version": self.candidate_generator_version,
            "scorer_namespace": self.scorer_namespace,
            "scorer_version": self.scorer_version,
        }


def resolve_teacher(version: str = DEFAULT_TEACHER_VERSION,
                    root: Optional[Path] = None) -> TeacherRuntimeSpec:
    if version == "teacher_v5_pdm_lite":
        raise ValueError(
            "Teacher v5 is historical data only; reproduce its recorded Git commit "
            "instead of mixing it with the current v4 runtime")
    declaration = get_teacher_version(version)
    project = Path(root or ROOT).resolve()
    source = project / declaration.source_relative
    _require_sha(source, declaration.source_sha256)
    _require_sha(project / declaration.takeover_relative, declaration.takeover_sha256)
    _require_sha(project / declaration.upstream_agent_relative,
                 declaration.upstream_agent_sha256)
    commit = subprocess.check_output([
        "git", "-C", str(project / declaration.upstream_repo_relative),
        "rev-parse", "HEAD"], text=True).strip()
    if commit != declaration.upstream_commit:
        raise ValueError("Teacher upstream commit mismatch: {}".format(commit))
    manifest = project / declaration.bundle_manifest_relative
    if not manifest.is_file():
        raise FileNotFoundError(manifest)
    declared = json.loads(manifest.read_text(encoding="utf-8"))
    if declared.get("upstream_commit") != declaration.upstream_commit:
        raise ValueError("Teacher bundle upstream commit mismatch: {}".format(version))
    members = declared.get("member_sha256")
    if not isinstance(members, dict):
        raise ValueError("Teacher bundle has no member_sha256: {}".format(manifest))
    for name, expected in members.items():
        _require_sha(manifest.parent / name, expected)
    control_path = project / declaration.control_agent_relative
    shadow_path = project / declaration.shadow_agent_relative
    if declaration.control_backend_version != declaration.version:
        raise ValueError(
            "Teacher version closure is mixed: {} uses {}".format(
                declaration.version, declaration.control_backend_version))
    bundle_package = "src.onsite_common.teacher.{}".format(
        declaration.version.split("_", 2)[1])
    for entrypoint in (declaration.shadow_adapter_entrypoint,
                       declaration.scenario_bridge_entrypoint,
                       declaration.takeover_config_entrypoint,
                       declaration.takeover_machine_entrypoint):
        module = entrypoint.split(":", 1)[0]
        if not module.startswith(bundle_package + "."):
            raise ValueError("selected Teacher component is outside its bundle: " + entrypoint)
    for path in (control_path, shadow_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    return TeacherRuntimeSpec(declaration, source, control_path, shadow_path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", choices=VERSIONS, default=DEFAULT_TEACHER_VERSION)
    args = parser.parse_args()
    print(json.dumps(resolve_teacher(args.version).to_dict(),
                     ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
