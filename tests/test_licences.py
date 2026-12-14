"""Licence rules: only commercially licensed models, full licence info exposed, guard enforced."""

from dataclasses import replace
from pathlib import Path

import pytest

from api.ml.catalogue import CATALOGUE
from api.ml.recognisers import ALL_RECOGNISERS
from api.ml.registry import _ensure_commercially_licensed

SERVICE_ROOT = Path(__file__).resolve().parent.parent
EXPECTED = {"YuNet": "MIT", "MediaPipe": "Apache-2.0", "FaceMesh": "Apache-2.0",
            "SFace": "Apache-2.0", "AuraFace": "Apache-2.0"}
REMOVED = {"ArcFace", "DeepFace", "FaceNet", "RetinaFace", "YOLO face"}


def _files(**named):
    return {k: (f"{k}.jpg", v, "image/jpeg") for k, v in named.items()}


# ---- catalogue ---------------------------------------------------------------------
def test_catalogue_has_only_the_commercially_licensed_models():
    assert {k: m.licence_name for k, m in CATALOGUE.items()} == EXPECTED
    assert all(m.commercial_use for m in CATALOGUE.values())


def test_paid_models_are_removed():
    assert not REMOVED & set(CATALOGUE)
    assert {r.info.key for r in ALL_RECOGNISERS} == {"SFace", "AuraFace"}


@pytest.mark.parametrize("key", sorted(EXPECTED))
def test_each_model_has_complete_licence_details(key):
    m = CATALOGUE[key]
    assert m.licence_url.startswith("https://") and m.source_url.startswith("https://")
    assert m.copyright and m.weights and m.conditions
    assert (SERVICE_ROOT / m.licence_file).is_file()          # licence text is shipped


def test_licence_texts_match_their_licence():
    assert "MIT License" in (SERVICE_ROOT / "licences/MIT-YuNet.txt").read_text()
    assert "Apache License" in (SERVICE_ROOT / "licences/Apache-2.0.txt").read_text()


# ---- guard --------------------------------------------------------------------------
def test_registry_refuses_models_without_commercial_licence():
    class Fake:
        info = replace(CATALOGUE["SFace"], key="SomePaidModel", licence="paid")
    with pytest.raises(RuntimeError, match="SomePaidModel"):
        _ensure_commercially_licensed([Fake()])


def test_registry_accepts_free_models(registry):
    _ensure_commercially_licensed([*registry.detectors, registry.landmarker, *registry.recognisers])


# ---- API -----------------------------------------------------------------------------
def test_licences_endpoint(client):
    body = client.get("/licences").json()
    assert {e["model"]: e["licence_name"] for e in body} == EXPECTED
    assert all(e["commercial_use"] for e in body)
    loaded = {e["model"] for e in body if e["loaded"]}
    assert {"YuNet", "FaceMesh", "SFace"} <= loaded


def test_health_lists_no_paid_models(client):
    body = client.get("/health").json()
    assert not REMOVED & set(body["models_loaded"]) and not REMOVED & set(body["models_unavailable"])


def test_model_scores_carry_licence_info(client, scene_800):
    r = client.post("/face_detection", files=_files(image=scene_800)).json()
    assert r["detection_models"], "detectors run once image checks pass"
    for score in r["detection_models"]:
        assert score["licence"] == "free"
        assert score["licence_name"] == EXPECTED[score["model"]]
        assert score["licence_url"].startswith("https://")
