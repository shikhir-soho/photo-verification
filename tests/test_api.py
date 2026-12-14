"""API behaviour and the gating rules:
image checks fail -> no models called; face checks fail -> no comparison made."""

from tests.conftest import own_photo


def _files(**named):
    return {k: (f"{k}.jpg", v, "image/jpeg") for k, v in named.items()}


# ---- /face_detection ------------------------------------------------------------
def test_unreadable_file_fails_image_checks_without_models(client, spied):
    _, det, rec = spied
    r = client.post("/face_detection", files=_files(image=b"not an image")).json()
    assert r["status"] == "INVALID" and r["failed_stage"] == "image_checks"
    assert r["image_checks"][0]["name"] == "image_readable"
    assert det.calls == 0 and rec.calls == 0
    assert r["face_checks"] == [] and r["detection_models"] == []


def test_low_resolution_stops_before_any_model(client, spied, tiny_300):
    _, det, _ = spied
    r = client.post("/face_detection", files=_files(image=tiny_300)).json()
    assert r["status"] == "INVALID" and r["failed_stage"] == "image_checks"
    assert "Image resolution is too low (width, height, megapixels)." in r["failures"]
    assert det.calls == 0


def test_no_face_fails_face_checks(client, spied, scene_800):
    _, det, _ = spied
    r = client.post("/face_detection", files=_files(image=scene_800)).json()
    assert r["stages_completed"] == ["image_checks", "face_checks"]
    assert r["status"] == "INVALID" and r["failed_stage"] == "face_checks"
    assert r["failures"] == ["No face found."]
    assert det.calls >= 1


# ---- /face_similarity -------------------------------------------------------------
def test_similarity_no_models_if_either_image_fails_image_checks(client, spied, tiny_300, scene_800):
    _, det, rec = spied
    r = client.post("/face_similarity", files=_files(reference_image=tiny_300, candidate_image=scene_800)).json()
    assert r["status"] == "INVALID" and r["similarity"] is None
    assert r["reference"]["failed_stage"] == "image_checks"
    assert r["candidate"]["valid"] is None                      # image checks passed, face checks skipped
    assert r["candidate"]["stages_completed"] == ["image_checks"]
    assert det.calls == 0 and rec.calls == 0


def test_similarity_no_comparison_if_face_checks_fail(client, spied, scene_800):
    _, det, rec = spied
    r = client.post("/face_similarity", files=_files(reference_image=scene_800, candidate_image=scene_800)).json()
    assert r["status"] == "INVALID" and r["similarity"] is None
    assert r["reference"]["failed_stage"] == "face_checks"
    assert det.calls >= 2 and rec.calls == 0


# ---- request validation -------------------------------------------------------------
def test_missing_file_is_422(client):
    assert client.post("/face_similarity", files=_files(reference_image=b"x")).status_code == 422


def test_oversized_upload_is_413(client, scene_800):
    client.app.state.validation_service.settings.max_upload_mb = 0
    try:
        assert client.post("/face_detection", files=_files(image=scene_800)).status_code == 413
    finally:
        client.app.state.validation_service.settings.max_upload_mb = 15


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["decision_model"] == "SFace"


# ---- integration: your own consented photos (skipped if absent) ----------------------
def test_valid_photo_passes_detection(client):
    r = client.post("/face_detection", files=_files(image=own_photo("candidate.jpg"))).json()
    assert r["status"] == "VALID", r["failures"]
    assert r["detection_models"][0]["model"] == "YuNet"


def test_same_person_passes_similarity(client):
    r = client.post("/face_similarity", files=_files(reference_image=own_photo("reference.jpg"),
                                                     candidate_image=own_photo("candidate.jpg"))).json()
    assert r["status"] == "PASSED", r["message"]
    assert r["similarity"]["decision_model"] == "SFace"


# ---- per-model results ------------------------------------------------------------------
def test_each_model_is_reported_separately(client, scene_800):
    r = client.post("/face_detection", files=_files(image=scene_800)).json()
    det = {m["model"]: m for m in r["detection_models"]}
    assert det["YuNet"]["role"] == "primary" and det["YuNet"]["faces"] == 0
    assert det["YuNet"]["face_scores"] == [] and det["YuNet"]["boxes_px"] == []
    lm = r["landmark_models"]
    assert [m["model"] for m in lm] == ["FaceMesh"] and lm[0]["task"] == "landmarks"
    assert lm[0]["note"] == "No face found."


def test_no_models_reported_when_image_checks_fail(client, tiny_300):
    r = client.post("/face_detection", files=_files(image=tiny_300)).json()
    assert r["detection_models"] == [] and r["landmark_models"] == []
