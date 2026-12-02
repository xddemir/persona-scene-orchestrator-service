"""The study's sessions: the baseline scene, session plans, GET /sessions, the
order list, and the hashes they rely on.

Scenes are built through the real pipeline; only Pegasus is simulated.
"""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import pytest
import yaml
from fastapi.testclient import TestClient

from fakes import PEGASUS, PNG, FakePegasus, make_client, make_pipeline
from scene_orchestrator.api.app import create_app
from scene_orchestrator.manifest import SceneFrozen, manifest_path, read_manifest, record_hashes
from scene_orchestrator.mapping.rule_mapper import PLACES
from scene_orchestrator.models import SceneSpec
from scene_orchestrator.pipeline import derive_seed
from scene_orchestrator.sessions import (
    ORDERS,
    SessionError,
    SessionPlan,
    balanced_orders,
    make_plan,
    plan_path,
    read_plan,
    write_orders,
    write_plan,
)
from scene_orchestrator.study import DEFAULT_BASELINE_PLACE, StudyError, main, make_baseline

FIXTURES = Path(__file__).resolve().parent.parent / "fixtures" / "personas" / "chatbot"


def _raw(alias: str) -> dict:
    return json.loads((FIXTURES / f"{alias}.json").read_text(encoding="utf-8"))


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def study_config(config, tmp_path):
    return config.model_copy(update={"study_dir": tmp_path / "study"})


def _scene(out_dir, alias, sky_mode="procedural", pegasus=None):
    pipeline = make_pipeline(make_client(pegasus or FakePegasus()), out_dir)
    assert pipeline.run(_raw(alias), alias, sky_mode=sky_mode).usable


def _baseline(out_dir, place=DEFAULT_BASELINE_PLACE, **options):
    options.setdefault("sky_mode", "procedural")
    options.setdefault("allow_candidates", True)
    return make_baseline(out_dir, PLACES.get(place), None, **options)


def _plan_dict(**changes) -> dict:
    plan = {
        "participant": "P01", "partner": "P04", "order": "BAC",
        "environments": [
            {"label": "Environment 1", "condition": "B", "scene_id": "P04"},
            {"label": "Environment 2", "condition": "A", "scene_id": "P01"},
            {"label": "Environment 3", "condition": "C", "scene_id": "baseline"},
        ],
    }
    plan.update(changes)
    return plan


def _write_raw_plan(study_dir: Path, participant: str, plan: dict) -> None:
    path = study_dir / "sessions" / f"{participant}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(plan), encoding="utf-8")


# -- the baseline -----------------------------------------------------------


def test_the_baseline_is_a_neutral_persona_at_the_named_place(out_dir):
    outcome = _baseline(out_dir)
    assert outcome.status == "ok"
    assert outcome.persona.traits.model_dump() == dict.fromkeys(
        ["openness", "conscientiousness", "extraversion", "agreeableness", "neuroticism"], 0.5
    )
    spec = SceneSpec.model_validate_json((out_dir / "baseline" / "scene_spec.json").read_text())
    assert spec.scene_id == "baseline"
    assert spec.seed == derive_seed("baseline")
    assert spec.archetype == PLACES.get(DEFAULT_BASELINE_PLACE).setting

    entry = read_manifest(out_dir)["baseline"]
    assert entry["status"] == "ok"
    assert entry["place"]["id"] == DEFAULT_BASELINE_PLACE
    assert entry["place"]["forced"] is True
    assert entry["spec_sha256"] == _sha(out_dir / "baseline" / "scene_spec.json")
    assert entry["sky_sha256"] is None


def test_the_default_baseline_place_is_an_open_meadow():
    place = PLACES.get(DEFAULT_BASELINE_PLACE)
    assert place.setting == "meadow" and place.water == "none"


def test_the_place_is_a_parameter(out_dir):
    _baseline(out_dir, "forest_lake")
    assert read_manifest(out_dir)["baseline"]["place"]["id"] == "forest_lake"


def test_the_baseline_is_frozen_like_any_scene(out_dir):
    _baseline(out_dir)
    before = read_manifest(out_dir)["baseline"]
    with pytest.raises(SceneFrozen):
        _baseline(out_dir, "forest_lake")
    assert read_manifest(out_dir)["baseline"] == before

    _baseline(out_dir, "forest_lake", allow_overwrite=True)  # development
    assert read_manifest(out_dir)["baseline"]["place"]["id"] == "forest_lake"


def test_the_baseline_needs_a_place_the_study_may_use(out_dir):
    with pytest.raises(StudyError, match="candidate"):
        _baseline(out_dir, allow_candidates=False)
    rejected = PLACES.get("summit_top").model_copy(update={"status": "rejected"})
    with pytest.raises(StudyError, match="rejected"):
        make_baseline(out_dir, rejected, None, sky_mode="procedural", allow_candidates=True)
    assert "baseline" not in read_manifest(out_dir)


def test_baseline_is_not_a_participant_id_for_post_scenes(config):
    raw = _raw("P01")
    raw["user"]["alias"] = "baseline"
    with TestClient(create_app(config, image_gen=make_client(FakePegasus()))) as client:
        response = client.post("/scenes", json={"persona": raw})
    assert response.status_code == 422
    assert "study baseline" in response.json()["detail"]


# -- session plans ----------------------------------------------------------


def test_a_valid_plan_reads_back(study_config):
    _write_raw_plan(study_config.study_dir, "P01", _plan_dict())
    plan = read_plan(study_config.study_dir, "P01")
    assert plan.scene_ids == ["P04", "P01", "baseline"]
    assert read_plan(study_config.study_dir, "P02") is None


@pytest.mark.parametrize(
    "changes, reason",
    [
        ({"environments": _plan_dict()["environments"][:2]}, "2 environments, needs exactly 3"),
        (
            {"environments": [*_plan_dict()["environments"],
                              {"label": "Environment 4", "condition": "A", "scene_id": "P01"}]},
            "condition A listed more than once",
        ),
        (
            {"order": "ABB", "environments": [
                {"label": "1", "condition": "A", "scene_id": "P01"},
                {"label": "2", "condition": "B", "scene_id": "P04"},
                {"label": "3", "condition": "B", "scene_id": "P04"}]},
            "condition B listed more than once",
        ),
        (
            {"environments": [
                {"label": "Environment 1", "condition": "B", "scene_id": "P04"},
                {"label": "Environment 2", "condition": "A", "scene_id": "P02"},
                {"label": "Environment 3", "condition": "C", "scene_id": "baseline"}]},
            "condition A is scene 'P01', not 'P02'",
        ),
        (
            {"environments": [
                {"label": "Environment 1", "condition": "B", "scene_id": "P04"},
                {"label": "Environment 2", "condition": "A", "scene_id": "P01"},
                {"label": "Environment 3", "condition": "C", "scene_id": "P07"}]},
            "condition C is scene 'baseline', not 'P07'",
        ),
        ({"partner": "P05"}, "condition B is scene 'P05', not 'P04'"),
        (
            {"partner": "P01", "environments": [
                {"label": "Environment 1", "condition": "B", "scene_id": "P01"},
                {"label": "Environment 2", "condition": "A", "scene_id": "P01"},
                {"label": "Environment 3", "condition": "C", "scene_id": "baseline"}]},
            "the partner must be another participant",
        ),
        ({"order": "ABC"}, "the environments are in order BAC, not ABC"),
        ({"order": "BAD"}, "order 'BAD' is not one of"),
        ({"partner": "baseline"}, "'baseline' is the baseline scene, not a participant"),
        ({"condition": "A"}, "Extra inputs are not permitted"),
    ],
)
def test_a_plan_that_breaks_the_rules_is_refused_with_the_reason(study_config, changes, reason):
    _write_raw_plan(study_config.study_dir, "P01", _plan_dict(**changes))
    with pytest.raises(SessionError) as exc:
        read_plan(study_config.study_dir, "P01")
    assert reason in str(exc.value)


def test_a_plan_filed_under_another_participant_is_refused(study_config):
    _write_raw_plan(study_config.study_dir, "P02", _plan_dict())
    with pytest.raises(SessionError, match="the plan of 'P01', not 'P02'"):
        read_plan(study_config.study_dir, "P02")


def test_make_plan_labels_the_environments_in_order():
    plan = make_plan("P04", "P01", "CAB")
    assert [(e.label, e.condition, e.scene_id) for e in plan.environments] == [
        ("Environment 1", "C", "baseline"),
        ("Environment 2", "A", "P04"),
        ("Environment 3", "B", "P01"),
    ]
    assert SessionPlan.model_validate(_plan_dict()) == make_plan("P01", "P04", "BAC")


def test_a_plan_is_never_overwritten(study_config):
    path = write_plan(study_config.study_dir, make_plan("P01", "P04", "BAC"))
    before = path.read_bytes()
    with pytest.raises(SessionError, match="already exists"):
        write_plan(study_config.study_dir, make_plan("P01", "P05", "ABC"))
    assert path.read_bytes() == before


def test_the_session_plan_cli(study_config, tmp_path, capsys):
    config_file = _config_file(tmp_path, study_config)
    assert main(["session-plan", "P01", "--partner", "P04", "--order", "BAC",
                 "--config", str(config_file)]) == 0
    assert read_plan(study_config.study_dir, "P01") == make_plan("P01", "P04", "BAC")

    assert main(["session-plan", "P01", "--partner", "P05", "--order", "ABC",
                 "--config", str(config_file)]) == 2
    assert "already exists" in capsys.readouterr().err
    assert main(["session-plan", "P02", "--partner", "P02", "--order", "ABC",
                 "--config", str(config_file)]) == 2
    assert "another participant" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        main(["session-plan", "P03", "--partner", "P04", "--order", "AAB"])


# -- GET /sessions/{participant} -------------------------------------------


def _serve(config, pegasus=None):
    return TestClient(create_app(config, image_gen=make_client(pegasus or FakePegasus())))


def test_a_session_lists_its_three_scenes_with_their_hashes(study_config, out_dir):
    _scene(out_dir, "P01", "panorama")  # with an image
    _scene(out_dir, "P04")  # procedural: no image
    _baseline(out_dir)
    write_plan(study_config.study_dir, make_plan("P01", "P04", "BAC"))

    with _serve(study_config) as client:
        response = client.get("/sessions/P01")
    assert response.status_code == 200, response.text
    png = f"skybox_{derive_seed('P01')}.png"
    assert response.json() == {
        "participant": "P01",
        "partner": "P04",
        "order": "BAC",
        "environments": [
            {"label": "Environment 1", "condition": "B", "scene_id": "P04",
             "spec_sha256": _sha(out_dir / "P04" / "scene_spec.json"), "sky_sha256": None},
            {"label": "Environment 2", "condition": "A", "scene_id": "P01",
             "spec_sha256": _sha(out_dir / "P01" / "scene_spec.json"),
             "sky_sha256": hashlib.sha256(PNG).hexdigest()},
            {"label": "Environment 3", "condition": "C", "scene_id": "baseline",
             "spec_sha256": _sha(out_dir / "baseline" / "scene_spec.json"), "sky_sha256": None},
        ],
    }
    assert (out_dir / "P01" / png).read_bytes() == PNG


def test_the_hashes_are_the_manifests_not_recomputed(study_config, out_dir):
    _scene(out_dir, "P01")
    _scene(out_dir, "P04")
    _baseline(out_dir)
    write_plan(study_config.study_dir, make_plan("P01", "P04", "ABC"))
    recorded = read_manifest(out_dir)["P04"]["spec_sha256"]
    (out_dir / "P04" / "scene_spec.json").write_text("{}")  # changed behind its back

    with _serve(study_config) as client:
        environments = client.get("/sessions/P01").json()["environments"]
    assert environments[1]["spec_sha256"] == recorded


def test_no_plan_is_404(study_config):
    with _serve(study_config) as client:
        assert client.get("/sessions/P01").status_code == 404
        assert client.get("/sessions/..%2Fetc").status_code == 404


def test_missing_scenes_are_409_and_named(study_config, out_dir):
    _scene(out_dir, "P01")
    write_plan(study_config.study_dir, make_plan("P01", "P04", "BAC"))
    with _serve(study_config) as client:
        response = client.get("/sessions/P01")
    assert response.status_code == 409
    detail = response.json()["detail"]
    assert "P04 (not generated yet)" in detail and "baseline (not generated yet)" in detail
    assert "P01 (" not in detail


def test_a_failed_scene_counts_as_missing(study_config, out_dir):
    _scene(out_dir, "P01")
    _baseline(out_dir)
    pipeline = make_pipeline(make_client(FakePegasus()), out_dir)
    raw = _raw("P03")  # incomplete persona
    raw["user"]["alias"] = "P04"
    assert pipeline.run(raw, "P04").status == "failed"
    write_plan(study_config.study_dir, make_plan("P01", "P04", "BAC"))
    with _serve(study_config) as client:
        response = client.get("/sessions/P01")
    assert response.status_code == 409
    assert "P04 (not finished" in response.json()["detail"]


def test_a_scene_made_before_hashes_is_409_until_they_are_recorded(study_config, out_dir):
    _scene(out_dir, "P01")
    _scene(out_dir, "P04")
    _baseline(out_dir)
    manifest = read_manifest(out_dir)
    for key in ("spec_sha256", "sky_sha256"):
        del manifest["P04"][key]
    manifest_path(out_dir).write_text(json.dumps(manifest))
    write_plan(study_config.study_dir, make_plan("P01", "P04", "BAC"))

    with _serve(study_config) as client:
        response = client.get("/sessions/P01")
        assert response.status_code == 409
        assert "study hashes P04" in response.json()["detail"]

        record_hashes(out_dir, "P04")
        assert client.get("/sessions/P01").status_code == 200


def test_an_invalid_plan_is_500_with_the_reason(study_config):
    _write_raw_plan(study_config.study_dir, "P01", _plan_dict(order="ABC"))
    with _serve(study_config) as client:
        response = client.get("/sessions/P01")
    assert response.status_code == 500
    assert "in order BAC, not ABC" in response.json()["detail"]


# -- hashes of scenes made before they were recorded -----------------------


def test_hashes_are_added_but_never_replaced(out_dir):
    _scene(out_dir, "P04")
    manifest = read_manifest(out_dir)
    del manifest["P04"]["spec_sha256"], manifest["P04"]["sky_sha256"]
    manifest_path(out_dir).write_text(json.dumps(manifest))

    entry = record_hashes(out_dir, "P04")
    assert entry["spec_sha256"] == _sha(out_dir / "P04" / "scene_spec.json")
    (out_dir / "P04" / "scene_spec.json").write_text("{}")
    assert record_hashes(out_dir, "P04")["spec_sha256"] == entry["spec_sha256"]
    with pytest.raises(ValueError):
        record_hashes(out_dir, "P99")


def test_the_hashes_cli_fills_in_every_scene_without_them(study_config, tmp_path, out_dir, capsys):
    _scene(out_dir, "P01")
    _scene(out_dir, "P04")
    manifest = read_manifest(out_dir)
    for alias in ("P01", "P04"):
        del manifest[alias]["spec_sha256"]
    manifest_path(out_dir).write_text(json.dumps(manifest))

    assert main(["hashes", "--config", str(_config_file(tmp_path, study_config))]) == 0
    assert all("spec_sha256" in read_manifest(out_dir)[a] for a in ("P01", "P04"))
    assert "P01: spec " in capsys.readouterr().out


# -- orders ----------------------------------------------------------------


def test_every_order_is_used_equally_often():
    slots = balanced_orders(18, seed=7)
    assert len(slots) == 18
    assert Counter(slots) == dict.fromkeys(ORDERS, 3)


def test_the_shuffle_is_the_seeds():
    assert balanced_orders(18, 7) == balanced_orders(18, 7)
    assert balanced_orders(18, 7) != balanced_orders(18, 8)
    assert balanced_orders(18, 7) != sorted(balanced_orders(18, 7))


@pytest.mark.parametrize("n", [0, 4, 17, -6])
def test_n_must_be_a_multiple_of_six(n):
    with pytest.raises(SessionError, match="multiple of 6"):
        balanced_orders(n, 1)


def test_the_orders_cli_writes_the_csv_once(study_config, tmp_path, capsys):
    config_file = _config_file(tmp_path, study_config)
    assert main(["orders", "--n", "18", "--seed", "42", "--config", str(config_file)]) == 0
    path = study_config.study_dir / "orders.csv"
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert list(rows[0]) == ["slot", "order", "participant"]
    assert [int(r["slot"]) for r in rows] == list(range(1, 19))
    assert [r["order"] for r in rows] == balanced_orders(18, 42)
    assert all(r["participant"] == "" for r in rows)

    before = path.read_bytes()
    assert main(["orders", "--n", "18", "--seed", "43", "--config", str(config_file)]) == 2
    assert "never overwritten" in capsys.readouterr().err
    assert path.read_bytes() == before
    with pytest.raises(SessionError):
        write_orders(path, 18, 1)


def test_the_baseline_cli(study_config, tmp_path, out_dir, capsys):
    config_file = _config_file(tmp_path, study_config)
    args = ["baseline", "--sky-mode", "procedural", "--config", str(config_file)]
    assert main(args) == 0
    assert "baseline: ok. Place open_meadow" in capsys.readouterr().out
    assert main([*args, "--place", "forest_lake"]) == 2
    assert "frozen" in capsys.readouterr().err
    assert main([*args, "--place", "forest_lake", "--force"]) == 0
    assert read_manifest(out_dir)["baseline"]["place"]["id"] == "forest_lake"
    assert main([*args, "--place", "nowhere", "--force"]) == 2


def test_the_baseline_cli_wants_pegasus_for_a_panorama(
    study_config, tmp_path, out_dir, capsys, monkeypatch
):
    from scene_orchestrator.clients.image_gen import PegasusShell

    monkeypatch.setattr(PegasusShell, "check", lambda self: "no shared SSH connection")
    assert main(["baseline", "--config", str(_config_file(tmp_path, study_config))]) == 2
    assert "no shared SSH connection" in capsys.readouterr().err
    assert not out_dir.exists()


def _config_file(tmp_path: Path, config) -> Path:
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump({
        "out_dir": str(config.out_dir), "study_dir": str(config.study_dir),
        "places": {"allow_candidates": True}, "image_gen": PEGASUS,
    }))
    return path
