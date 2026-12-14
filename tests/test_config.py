"""etl/config.ini is the single source of configuration; env vars override per environment."""

import pytest

from api.config import DEFAULT_CONFIG, load_settings


def test_config_ini_loads_with_types():
    s = load_settings(DEFAULT_CONFIG)
    assert s.decision_model == "SFace"
    assert s.thresholds.pass_confidence == 95.0
    assert "eyes_open" in s.blocking_checks and "no_sunglasses" in s.alert_checks
    assert s.allowed_formats == ["JPEG", "PNG", "WEBP", "BMP"]


def test_environment_overrides(monkeypatch):
    monkeypatch.setenv("COMPARISON_MODELS", "false")
    monkeypatch.setenv("MAX_UPLOAD_MB", "5")
    monkeypatch.setenv("APP_ENV", "stage")
    s = load_settings(DEFAULT_CONFIG)
    assert s.comparison_models is False and s.max_upload_mb == 5 and s.app_env == "stage"


def test_missing_config_file_fails_fast(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_settings(tmp_path / "missing.ini")


def test_ping(client):
    assert client.get("/ping").json() == {"status": "ok"}
