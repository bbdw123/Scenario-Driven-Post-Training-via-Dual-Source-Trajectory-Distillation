from pathlib import Path

import pytest

from src.onsite_common.runtime.closed_loop_eval import (
    RouteSelectionError, _command, build_parser, resolve_route_ids,
)


ROOT = Path(__file__).resolve().parents[1]


def test_parser_requires_model_and_checkpoint():
    args = build_parser().parse_args([
        '--model', 'uniad', '--checkpoint', 'weights/models/uniad/official/uniad_base_b2d.pth',
        '--route-id', '27515', '--dry-run'])
    assert args.model == 'uniad'
    assert args.route_ids == ['27515']


def test_route_file_must_match_canonical_xml():
    route_xml = ROOT / 'third_party/official/competition/onsite-train-test-integration/leaderboard/data/bench2drive220.xml'
    assert resolve_route_ids(ROOT, 'b2d', route_file=route_xml)[:1]


def test_explicit_route_id_must_exist_in_canonical_xml():
    with pytest.raises(RouteSelectionError, match='absent from canonical'):
        resolve_route_ids(ROOT, 'b2d', route_ids=['does-not-exist'])


def test_part_b_route_file_is_checked_against_b_source():
    route_xml = ROOT / 'third_party/official/competition/onsite-train-test-integration/leaderboard/data/partB.xml'
    route_ids = resolve_route_ids(ROOT, 'b', route_file=route_xml)
    assert route_ids
    assert all(route_id.startswith('66') for route_id in route_ids)


def test_route_directory_collects_all_canonical_xml_routes(tmp_path):
    source = ROOT / 'third_party/official/competition/onsite-train-test-integration/leaderboard/data/bench2drive220.xml'
    route_dir = tmp_path / 'routes'
    route_dir.mkdir()
    (route_dir / 'part.xml').write_bytes(source.read_bytes())
    route_ids = resolve_route_ids(ROOT, 'b2d', route_dir=route_dir)
    assert len(route_ids) > 1
    assert route_ids == sorted(route_ids)


def test_route_xml_semantic_mismatch_is_rejected(tmp_path):
    source = ROOT / 'third_party/official/competition/onsite-train-test-integration/leaderboard/data/bench2drive220.xml'
    altered = tmp_path / 'altered.xml'
    text = source.read_text()
    altered.write_text(text.replace('id="27515" road_id="24" town="Town03"', 'id="27515" road_id="24" town="Town99"', 1))
    with pytest.raises(RouteSelectionError, match='differs from canonical'):
        resolve_route_ids(ROOT, 'b2d', route_file=altered)


def test_command_forces_no_capture_and_existing_series_worker():
    args = build_parser().parse_args([
        '--model', 'uniad', '--checkpoint', 'weights/models/uniad/official/uniad_base_b2d.pth',
        '--route-id', '27515', '--series-id', 'eval_smoke', '--dry-run'])
    command = _command(args, ROOT, ['27515'])
    assert '--no-collect-data' in command
    assert 'closed-loop-series' in command
    assert '--collect-data' not in command
    assert command[command.index('--drive-mode') + 1] == 'uniad'


def test_registered_candidate_record_is_forwarded(tmp_path):
    checkpoint = tmp_path / "candidate.pth"
    checkpoint.write_bytes(b"checkpoint")
    record = tmp_path / "candidate.json"
    record.write_text("{}")
    args = build_parser().parse_args(["--model", "uniad", "--checkpoint", str(checkpoint),
                                       "--candidate-record", str(record), "--route-id", "27515"])
    command = _command(args, ROOT, ["27515"])
    assert command[command.index("--candidate-record") + 1] == str(record)
    assert "--no-collect-data" in command
