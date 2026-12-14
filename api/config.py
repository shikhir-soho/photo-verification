"""Service configuration.

All values live in etl/config.ini (the single source of truth); this module only gives them
types. Environment variables override [DEFAULT] values per environment:

  APP_ENV            dev / stage / prod (informational, shown in /health)
  CONFIG_PATH        alternative config.ini
  MODELS_DIR         model weights folder
  MAX_UPLOAD_MB      per-file upload limit
  COMPARISON_MODELS  true / false - load the optional comparison models
  CORS_ORIGIN_REGEX  browser origins allowed to call the API
"""

from __future__ import annotations

import os
from configparser import ConfigParser
from functools import lru_cache
from pathlib import Path

from pydantic import BaseModel, field_validator

ROOT = Path(__file__).resolve().parent.parent          # repository root
DEFAULT_CONFIG = ROOT / "etl" / "config.ini"
ENV_OVERRIDES = {"MODELS_DIR": "models_dir", "MAX_UPLOAD_MB": "max_upload_mb",
                 "COMPARISON_MODELS": "comparison_models", "CORS_ORIGIN_REGEX": "cors_origin_regex"}


class Thresholds(BaseModel):
    # Stage 1: image checks (no models)
    max_working_side_px: int
    image_min_width_px: int
    image_min_height_px: int
    image_min_megapixels: float
    print_width_mm: float
    effective_ppi_min: float
    embedded_ppi_min: float
    image_brightness_min: float
    image_brightness_max: float
    image_contrast_min: float
    image_sharpness_min: float
    image_noise_max: float
    colourfulness_min: float
    # Stage 2: face checks
    detector_score_min: float
    significant_face_ratio: float
    primary_dominance_min: float
    face_min_side_px: int
    eye_distance_min_px: int
    detail_eye_distance_min_px: int
    face_area_ratio_min: float
    face_area_ratio_max: float
    face_center_offset_max: float
    face_edge_margin_min: float
    landmarks_inside_min: float
    eye_open_ratio_min: float
    eye_uncertain_ratio: float
    eye_white_share_min: float
    sunglasses_certain_ratio: float
    sunglasses_dark_ratio: float
    forehead_skin_min: float
    skin_colour_distance: float
    roll_max_deg: float
    yaw_asymmetry_max: float
    pitch_ratio_min: float
    pitch_ratio_max: float
    face_sharpness_min: float
    face_brightness_min: float
    face_brightness_max: float
    face_contrast_min: float
    clipped_pct_max: float
    lighting_balance_max: float
    # Stage 3: similarity
    pass_confidence: float
    confidence_steepness: float


class Settings(BaseModel):
    app_env: str = "local"
    models_dir: str
    max_upload_mb: int
    allowed_formats: list[str]
    comparison_models: bool
    decision_model: str
    cors_origin_regex: str
    blocking_checks: set[str]
    alert_checks: set[str]
    accessories_block: bool
    thresholds: Thresholds

    @field_validator("allowed_formats", "blocking_checks", "alert_checks", mode="before")
    @classmethod
    def _split_list(cls, v):
        return [s.strip() for s in v.split(",") if s.strip()] if isinstance(v, str) else v

    @field_validator("models_dir")
    @classmethod
    def _resolve_models_dir(cls, v: str) -> str:
        p = Path(v)
        return str(p if p.is_absolute() else ROOT / p)

    def severity(self, check: str) -> str:
        if check in self.blocking_checks or (self.accessories_block and check in self.alert_checks):
            return "blocking"
        return "alert" if check in self.alert_checks else "warning"

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024


def load_settings(path: str | Path | None = None) -> Settings:
    parser = ConfigParser()
    config_file = Path(path or os.environ.get("CONFIG_PATH") or DEFAULT_CONFIG)
    if not parser.read(config_file):
        raise FileNotFoundError(f"Config file not found: {config_file}")
    values = dict(parser["DEFAULT"])
    values.update({key: os.environ[env] for env, key in ENV_OVERRIDES.items() if env in os.environ})
    values["app_env"] = os.environ.get("APP_ENV", "local")
    thresholds = {k: v for k, v in parser["thresholds"].items() if k not in parser.defaults()}
    return Settings(**values, thresholds=Thresholds(**thresholds))


@lru_cache
def get_settings() -> Settings:
    return load_settings()
