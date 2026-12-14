"""Optional per-request threshold overrides for /face_detection and /face_similarity.

Every threshold below can be sent as an optional multipart form field next to the image(s).
Fields left out (or sent empty) keep the value from etl/config.ini. Overrides apply to that
request only; the service configuration is never changed.
"""

from __future__ import annotations

import inspect
from typing import Annotated, Any, Optional

from fastapi import Form, HTTPException, status

from api.config import Settings, Thresholds

# name: (type, constraints, description)
IMAGE_CHECK_PARAMS: dict[str, tuple[type, dict[str, Any], str]] = {
    "max_working_side_px": (int, dict(ge=320, le=4096),
                            "Longest side (px) the image is downscaled to before analysis."),
    "image_min_width_px": (int, dict(ge=1), "image_resolution: minimum width (px)."),
    "image_min_height_px": (int, dict(ge=1), "image_resolution: minimum height (px)."),
    "image_min_megapixels": (float, dict(ge=0), "image_resolution: minimum megapixels (checked as well as width and height)."),
    "print_width_mm": (float, dict(ge=0), "effective_ppi: target print width (mm). 0 turns the check off."),
    "effective_ppi_min": (float, dict(ge=0), "effective_ppi: minimum PPI at the print width."),
    "embedded_ppi_min": (float, dict(ge=0), "embedded_ppi: minimum PPI in the file metadata. 0 turns the check off."),
    "image_brightness_min": (float, dict(ge=0, le=255), "image_brightness: minimum mean brightness (0-255)."),
    "image_brightness_max": (float, dict(ge=0, le=255), "image_brightness: maximum mean brightness (0-255)."),
    "image_contrast_min": (float, dict(ge=0), "image_contrast: minimum contrast."),
    "image_sharpness_min": (float, dict(ge=0), "image_sharpness: minimum whole-image sharpness."),
    "image_noise_max": (float, dict(ge=0), "image_noise: maximum noise."),
    "colourfulness_min": (float, dict(ge=0), "colourfulness: minimum colourfulness (black & white check)."),
}

FACE_CHECK_PARAMS: dict[str, tuple[type, dict[str, Any], str]] = {
    "detector_score_min": (float, dict(ge=0, le=1), "detector_confidence: minimum detector score (0-1)."),
    "significant_face_ratio": (float, dict(ge=0, le=1),
                               "primary_face_clear: faces at least this share of the biggest face's area count."),
    "primary_dominance_min": (float, dict(ge=1),
                              "primary_face_clear: main face prominence must be this many times the next."),
    "face_min_side_px": (int, dict(ge=1), "face_size: minimum face side (px)."),
    "eye_distance_min_px": (int, dict(ge=1), "eye_distance: minimum distance between the eyes (px)."),
    "detail_eye_distance_min_px": (int, dict(ge=1),
                                   "Minimum eye distance (px) to inspect eyes, sunglasses and headwear."),
    "face_area_ratio_min": (float, dict(ge=0, le=1), "face_area_ratio: minimum share of the photo."),
    "face_area_ratio_max": (float, dict(ge=0, le=1), "face_area_ratio: maximum share of the photo."),
    "face_center_offset_max": (float, dict(ge=0, le=0.5), "face_centered: maximum offset from the centre."),
    "face_edge_margin_min": (float, dict(ge=0, le=0.5), "face_not_cropped: minimum margin to every edge."),
    "landmarks_inside_min": (float, dict(ge=0, le=1),
                             "face_fully_visible: minimum share of landmarks inside the photo."),
    "eye_open_ratio_min": (float, dict(ge=0, le=1), "eyes_open: minimum eye openness ratio."),
    "eye_uncertain_ratio": (float, dict(ge=0, le=1),
                            "eyes_open: below this ratio, eye-white must also be visible."),
    "eye_white_share_min": (float, dict(ge=0, le=1), "eyes_open / no_sunglasses: minimum visible eye-white share."),
    "sunglasses_certain_ratio": (float, dict(ge=0, le=2),
                                 "no_sunglasses: eye/cheek brightness below this = sunglasses."),
    "sunglasses_dark_ratio": (float, dict(ge=0, le=2),
                              "no_sunglasses: below this, sunglasses unless eye-white is visible."),
    "forehead_skin_min": (float, dict(ge=0, le=1), "no_hat_or_headwear: minimum share of visible forehead skin."),
    "skin_colour_distance": (float, dict(ge=0), "no_hat_or_headwear: maximum colour distance counted as skin."),
    "roll_max_deg": (float, dict(ge=0, le=90), "head_roll: maximum head tilt (degrees)."),
    "yaw_asymmetry_max": (float, dict(ge=0, le=1), "head_yaw: maximum left/right turn asymmetry."),
    "pitch_ratio_min": (float, dict(ge=0, le=2), "head_pitch: minimum up/down ratio."),
    "pitch_ratio_max": (float, dict(ge=0, le=2), "head_pitch: maximum up/down ratio."),
    "face_sharpness_min": (float, dict(ge=0), "face_sharpness: minimum face sharpness."),
    "face_brightness_min": (float, dict(ge=0, le=255), "face_brightness: minimum face brightness (0-255)."),
    "face_brightness_max": (float, dict(ge=0, le=255), "face_brightness: maximum face brightness (0-255)."),
    "face_contrast_min": (float, dict(ge=0), "face_contrast: minimum face contrast."),
    "clipped_pct_max": (float, dict(ge=0, le=100), "exposure_clipping: maximum % of clipped face pixels."),
    "lighting_balance_max": (float, dict(ge=0, le=2), "lighting_balance: maximum left/right shadow difference."),
}

OVERRIDE_PARAMS = {**IMAGE_CHECK_PARAMS, **FACE_CHECK_PARAMS}

# (lower, upper) pairs that must stay in order after overrides are applied
ORDERED_PAIRS = [
    ("image_brightness_min", "image_brightness_max"),
    ("face_area_ratio_min", "face_area_ratio_max"),
    ("pitch_ratio_min", "pitch_ratio_max"),
    ("face_brightness_min", "face_brightness_max"),
    ("eye_open_ratio_min", "eye_uncertain_ratio"),
    ("sunglasses_certain_ratio", "sunglasses_dark_ratio"),
]

_unknown = set(OVERRIDE_PARAMS) - set(Thresholds.model_fields)
assert not _unknown, f"Override params not in Thresholds: {_unknown}"


def threshold_overrides(**values) -> dict[str, float]:
    """FastAPI dependency: the override form fields that were actually sent."""
    return {k: v for k, v in values.items() if v is not None}


# One optional form field per threshold (shown individually in /docs).
threshold_overrides.__signature__ = inspect.Signature([
    inspect.Parameter(name, inspect.Parameter.KEYWORD_ONLY, default=None,
                      annotation=Annotated[Optional[typ], Form(description=f"{desc} Default: config.ini.",
                                                               **limits)])
    for name, (typ, limits, desc) in OVERRIDE_PARAMS.items()])


def apply_overrides(settings: Settings, overrides: dict[str, float]) -> Settings:
    """Settings for one request: config.ini values with the overrides on top."""
    if not overrides:
        return settings
    thresholds = settings.thresholds.model_copy(update=overrides)
    errors = [f"{lo} ({getattr(thresholds, lo)}) must not be greater than {hi} ({getattr(thresholds, hi)})"
              for lo, hi in ORDERED_PAIRS
              if (lo in overrides or hi in overrides) and getattr(thresholds, lo) > getattr(thresholds, hi)]
    if errors:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, errors)
    return settings.model_copy(update={"thresholds": thresholds})
