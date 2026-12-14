"""Orchestrates the staged pipeline. Gating rules:

  1. image checks   - no models. Any blocking failure stops here.
  2. face checks    - detector + landmarks (and detection comparison models).
                      Any blocking failure stops here.
  3. similarity     - recognisers run ONLY when every image passed stages 1 and 2.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from api.config import Settings
from api.ml.base import Face
from api.ml.registry import ModelRegistry
from api.schemas import (FaceDetectionResponse, FaceSimilarityResponse, ImageInfo, ImageValidation,
                         PrimaryFace, SimilarityResult)
from api.services import model_scores
from api.services.face_checks import run_face_checks
from api.services.image_checks import run_image_checks
from api.services.image_io import ImageData


@dataclass
class _Validated:
    """Public result + the in-memory image/face needed by later stages."""
    result: ImageValidation
    image: ImageData | None = None
    face: Face | None = None

    @property
    def ok(self) -> bool:
        return self.result.valid


class ValidationService:
    def __init__(self, registry: ModelRegistry, settings: Settings):
        self.registry, self.settings = registry, settings

    # ---- public use cases ---------------------------------------------------
    def face_detection(self, data: bytes, settings: Settings | None = None) -> FaceDetectionResponse:
        """`settings` = per-request settings (threshold overrides); defaults to the service config."""
        start, s = time.perf_counter(), settings or self.settings
        v = self._image_stage(data, s)
        if v.ok:
            self._face_stage(v, s)
        return FaceDetectionResponse(status="VALID" if v.ok else "INVALID",
                                     processing_ms=_ms(start), **v.result.model_dump())

    def face_similarity(self, reference: bytes, candidate: bytes,
                        settings: Settings | None = None) -> FaceSimilarityResponse:
        start, s = time.perf_counter(), settings or self.settings
        ref, cand = self._image_stage(reference, s), self._image_stage(candidate, s)
        if ref.ok and cand.ok:                      # no models until BOTH pass image checks
            self._face_stage(ref, s)
            self._face_stage(cand, s)

        if not (ref.ok and cand.ok):
            for v in (ref, cand):
                if v.ok and "face_checks" not in v.result.stages_completed:
                    v.result.valid = None           # passed image checks; face checks skipped
            return FaceSimilarityResponse(status="INVALID", message=_invalid_message(ref, cand),
                                          reference=ref.result, candidate=cand.result, processing_ms=_ms(start))

        similarity = self._compare(ref, cand)
        return FaceSimilarityResponse(
            status="PASSED" if similarity.passed else "FAILED",
            message=f"{similarity.decision_model} confidence {similarity.confidence} "
                    f"({'above' if similarity.passed else 'not above'} {similarity.pass_threshold}).",
            reference=ref.result, candidate=cand.result, similarity=similarity, processing_ms=_ms(start))

    # ---- stages ---------------------------------------------------------------
    def _image_stage(self, data: bytes, settings: Settings) -> _Validated:
        report, img = run_image_checks(data, settings)
        result = ImageValidation(valid=report.passed, image_checks=report.checks, stages_completed=["image_checks"],
                                 alerts=report.alerts, image=_image_info(img, settings))
        if not report.passed:
            result.failed_stage, result.failures = "image_checks", report.failures
        return _Validated(result, img)

    def _face_stage(self, v: _Validated, settings: Settings) -> None:
        with self.registry.lock:
            analysis = run_face_checks(v.image, self.registry, settings)
            v.result.detection_models = model_scores.score_detectors(v.image.bgr, self.registry,
                                                                     v.image.to_original)
            v.result.landmark_models = model_scores.score_landmarker(self.registry, analysis.landmarks)
        report, r = analysis.report, v.result
        r.face_checks, r.alerts = report.checks, r.alerts + report.alerts
        r.stages_completed.append("face_checks")
        v.face = analysis.primary
        if analysis.primary is not None:
            f, k = analysis.primary, v.image.to_original
            r.primary_face = PrimaryFace(box_px=[int(x * k) for x in f.box], detector_score=round(f.score, 3),
                                         faces_found=len(analysis.faces))
        if not report.passed:
            r.valid, r.failed_stage, r.failures = False, "face_checks", report.failures

    def _compare(self, ref: _Validated, cand: _Validated) -> SimilarityResult:
        t = self.settings.thresholds
        with self.registry.lock:
            scores = model_scores.score_recognisers(ref.image.bgr, ref.face, cand.image.bgr, cand.face,
                                                    self.registry, t.confidence_steepness)
        decision = next(s for s in scores if s.model == self.registry.decision.info.key)
        if decision.confidence is None:
            raise RuntimeError(f"Decision model {decision.model} failed: {decision.error}")
        return SimilarityResult(decision_model=decision.display_name, confidence=decision.confidence,
                                band=model_scores.confidence_band(decision.confidence),
                                pass_threshold=t.pass_confidence, passed=decision.confidence > t.pass_confidence,
                                cosine_similarity=decision.cosine_similarity, models=scores)


# ---------------------------------------------------------------------------
def _image_info(img: ImageData | None, settings: Settings) -> ImageInfo | None:
    if img is None:
        return None
    w, h = img.original_size
    mm = settings.thresholds.print_width_mm
    return ImageInfo(width_px=w, height_px=h, megapixels=round(w * h / 1e6, 2), format=img.format,
                     embedded_ppi=None if img.embedded_ppi is None else [round(v) for v in img.embedded_ppi],
                     effective_ppi=round(w / (mm / 25.4)) if mm else None)


def _invalid_message(ref: _Validated, cand: _Validated) -> str:
    parts = [f"{name} image failed {v.result.failed_stage.replace('_', ' ')}"
             for name, v in (("Reference", ref), ("Candidate", cand)) if v.result.failed_stage]
    return "; ".join(parts) + ". Faces were not compared."


def _ms(start: float) -> int:
    return round((time.perf_counter() - start) * 1000)
