"""API response models."""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel

from api.domain.checks import CheckResult


class ModelScore(BaseModel):
    """One model's own output, reported separately for every model the service ran."""
    model: str
    display_name: str
    task: Literal["detection", "landmarks", "similarity"]
    role: Literal["primary", "decision", "comparison"] = "comparison"   # primary/decision = used for the result
    licence: Literal["free", "paid", "check"]
    licence_name: str
    licence_url: str
    licence_note: str
    available: bool = True
    confidence: Optional[float] = None          # 0-100 (detection: best face; similarity: match confidence)
    faces: Optional[int] = None                 # detection only
    face_scores: Optional[list[float]] = None   # detection only: every face's confidence, 0-100
    boxes_px: Optional[list[list[int]]] = None  # detection only: every face's x, y, w, h (original-image pixels)
    landmark_points: Optional[int] = None       # landmarks only: points found on the primary face
    cosine_similarity: Optional[float] = None   # similarity only
    threshold: Optional[float] = None           # similarity only: cosine mapped to confidence 50
    time_ms: Optional[int] = None
    note: Optional[str] = None                  # e.g. why a model was not run
    error: Optional[str] = None


class ImageInfo(BaseModel):
    width_px: int
    height_px: int
    megapixels: float
    format: Optional[str]
    embedded_ppi: Optional[list[int]]
    effective_ppi: Optional[int]


class PrimaryFace(BaseModel):
    box_px: list[int]                           # x, y, w, h in original-image pixels
    detector_score: float
    faces_found: int


class ImageValidation(BaseModel):
    valid: Optional[bool]                       # None = not fully evaluated (later stage skipped)
    stages_completed: list[Literal["image_checks", "face_checks"]] = []
    failed_stage: Optional[Literal["image_checks", "face_checks"]] = None
    failures: list[str] = []
    alerts: list[str] = []
    image: Optional[ImageInfo] = None
    primary_face: Optional[PrimaryFace] = None
    detection_models: list[ModelScore] = []     # every face detector, run on this image
    landmark_models: list[ModelScore] = []      # face landmarker, run on this image's primary face
    image_checks: list[CheckResult] = []
    face_checks: list[CheckResult] = []


class FaceDetectionResponse(ImageValidation):
    status: Literal["VALID", "INVALID"]
    processing_ms: int
    config_overrides: dict[str, float] = {}     # thresholds overridden for this request


class SimilarityResult(BaseModel):
    decision_model: str
    confidence: float
    band: str
    pass_threshold: float
    passed: bool
    cosine_similarity: float
    models: list[ModelScore]


class FaceSimilarityResponse(BaseModel):
    status: Literal["PASSED", "FAILED", "INVALID"]
    message: str
    reference: ImageValidation
    candidate: ImageValidation
    similarity: Optional[SimilarityResult] = None
    processing_ms: int
    config_overrides: dict[str, float] = {}     # thresholds overridden for this request


class LicenceInfo(BaseModel):
    model: str
    display_name: str
    task: Literal["detection", "landmarks", "similarity"]
    commercial_use: bool
    licence_name: str
    licence_url: str
    licence_file: str
    copyright: str
    source_url: str
    weights: str
    conditions: str
    usage_notes: str
    loaded: bool

    @classmethod
    def from_info(cls, info, loaded: bool) -> "LicenceInfo":
        return cls(model=info.key, display_name=info.display_name, task=info.task,
                   commercial_use=info.commercial_use, licence_name=info.licence_name,
                   licence_url=info.licence_url, licence_file=info.licence_file, copyright=info.copyright,
                   source_url=info.source_url, weights=info.weights, conditions=info.conditions,
                   usage_notes=info.usage_notes, loaded=loaded)


class HealthResponse(BaseModel):
    status: Literal["ok"]
    app_env: str
    decision_model: str
    models_loaded: list[str]
    models_unavailable: dict[str, str]
