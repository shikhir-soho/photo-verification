"""Per-request threshold overrides (optional form fields on both validation endpoints)."""

from api.config import Thresholds
from api.overrides import OVERRIDE_PARAMS
from tests.test_api import _files

# Lets the 300x300 synthetic image through stage 1 (resolution + print PPI)
SMALL_OK = {"image_min_width_px": "200", "image_min_height_px": "200",
            "image_min_megapixels": "0.05", "print_width_mm": "0"}


def test_every_override_is_a_config_threshold():
    assert set(OVERRIDE_PARAMS) <= set(Thresholds.model_fields)
    assert "pass_confidence" not in OVERRIDE_PARAMS


def test_no_overrides_keeps_config(client, tiny_300):
    r = client.post("/face_detection", files=_files(image=tiny_300)).json()
    assert r["failed_stage"] == "image_checks" and r["config_overrides"] == {}


def test_overrides_change_the_checks(client, spied, tiny_300):
    _, det, _ = spied
    r = client.post("/face_detection", files=_files(image=tiny_300), data=SMALL_OK).json()
    checks = {c["name"]: c for c in r["image_checks"]}
    assert checks["image_resolution"]["passed"] and ">= 200x200" in checks["image_resolution"]["requirement"]
    assert "effective_ppi" not in checks                          # print_width_mm = 0 turns it off
    assert r["failed_stage"] == "face_checks" and det.calls >= 1  # got past stage 1
    assert r["config_overrides"]["image_min_width_px"] == 200


def test_overrides_are_per_request_only(client, tiny_300):
    client.post("/face_detection", files=_files(image=tiny_300), data=SMALL_OK)
    assert client.app.state.validation_service.settings.thresholds.image_min_width_px == 600
    r = client.post("/face_detection", files=_files(image=tiny_300)).json()
    assert r["failed_stage"] == "image_checks"


def test_similarity_applies_overrides_to_both_images(client, tiny_300):
    r = client.post("/face_similarity", files=_files(reference_image=tiny_300, candidate_image=tiny_300),
                    data=SMALL_OK).json()
    assert r["reference"]["failed_stage"] == r["candidate"]["failed_stage"] == "face_checks"
    assert r["config_overrides"]["print_width_mm"] == 0


def test_empty_field_is_ignored(client, tiny_300):
    r = client.post("/face_detection", files=_files(image=tiny_300), data={"detector_score_min": ""}).json()
    assert r["config_overrides"] == {}


def test_out_of_range_override_is_422(client, tiny_300):
    r = client.post("/face_detection", files=_files(image=tiny_300), data={"detector_score_min": "2"})
    assert r.status_code == 422


def test_min_above_max_is_422(client, tiny_300):
    r = client.post("/face_detection", files=_files(image=tiny_300), data={"image_brightness_min": "240"})
    assert r.status_code == 422 and "image_brightness_max" in r.json()["detail"][0]


def test_resolution_reports_which_limit_failed(client, tiny_300):
    data = {"image_min_width_px": "200", "image_min_height_px": "200"}       # megapixels still 0.36
    r = client.post("/face_detection", files=_files(image=tiny_300), data=data).json()
    res = next(c for c in r["image_checks"] if c["name"] == "image_resolution")
    assert not res["passed"] and res["message"] == "Image resolution is too low (megapixels)."
    assert res["value"] == "300x300 (0.09 MP)"


def test_embedded_ppi_zero_turns_check_off(client, tiny_300):
    r = client.post("/face_detection", files=_files(image=tiny_300), data={"embedded_ppi_min": "0"}).json()
    assert next(c for c in r["image_checks"] if c["name"] == "embedded_ppi")["passed"]
