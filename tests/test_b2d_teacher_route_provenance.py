import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from src.onsite_common.collection.base import CollectionRequest
from src.onsite_common.teacher.collector import TeacherCollector


class TeacherRouteProvenanceTest(unittest.TestCase):
    def test_standalone_worker_receives_configured_and_explicit_route_identity(self):
        root = Path(__file__).resolve().parents[1]
        version = "teacher_v4_multimodal"
        profile = SimpleNamespace(teacher_generator=version, sensor_capture_hz=2, heavy_hz=2)
        legacy = CollectionRequest(
            root=root, output_dir=root / "runtime", route_id="30596", repeat=0,
            profile=profile, controller="teacher", collect_data=False,
            port=3719, tm_port=8719, map_override="Town13", route_xml=root / "routes.xml",
        )
        digest = "0123456789abcdef" * 4
        official = replace(
            legacy, route_source_kind="official_b2d_v004_xml", route_xml_sha256=digest,
        )
        spec = SimpleNamespace(version=version, environment={})
        with patch("src.onsite_common.teacher.collector.resolve_teacher", return_value=spec):
            for request, kind, sha in (
                (legacy, "configured_project_source", ""),
                (official, "official_b2d_v004_xml", digest),
            ):
                with self.subTest(route_source_kind=kind):
                    env = TeacherCollector().worker_invocation(request, root / "results").environment
                    self.assertEqual(env["ONSITE_ROUTE_SOURCE_KIND"], kind)
                    self.assertEqual(env["ONSITE_ROUTE_XML_SHA256"], sha)
                    self.assertEqual(env["ONSITE_DRIVE_MODE"], "teacher")
                    self.assertEqual(env["ONSITE_TEACHER_VERSION"], version)
                    self.assertNotIn("UNIAD_VARIANT", env)
                    self.assertNotIn("UNIAD_CHECKPOINT", env)
