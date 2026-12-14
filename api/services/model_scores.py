"""Runs each detector / recogniser and turns its output into a ModelScore.
Timing, error capture and 'not installed' rows live here once. Caller holds the registry lock."""

from __future__ import annotations

import math
import time
from typing import Callable

import numpy as np

from api.ml.base import Face
from api.ml.catalogue import ModelInfo
from api.ml.registry import ModelRegistry
from api.schemas import ModelScore


def similarity_confidence(cos: float, threshold: float, steepness: float) -> float:
    """Logistic map of cosine similarity to 0-100; 50 = on the model's threshold."""
    z = max(min((cos - threshold) / steepness, 50), -50)
    return round(100.0 / (1.0 + math.exp(-z)), 1)


def confidence_band(ci: float) -> str:
    for limit, band in ((97, "Very high"), (85, "High"), (50, "Moderate - manual review advised"),
                        (15, "Low - likely a different person")):
        if ci >= limit:
            return band
    return "No match"


def _role(info: ModelInfo, registry: ModelRegistry) -> str:
    primary = {registry.primary_detector.info.key, registry.landmarker.info.key}
    if info.key == registry.decision.info.key:
        return "decision"
    return "primary" if info.key in primary else "comparison"


def score_detectors(bgr: np.ndarray, registry: ModelRegistry, to_original: float = 1.0) -> list[ModelScore]:
    """Every detector on the whole image. Primary-detector faces are re-detected here so each model's
    output is reported the same way (fast: a few ms per detector)."""
    def run(det):
        faces = sorted(det.detect(bgr), key=lambda f: f.score, reverse=True)
        return {"confidence": round(max((f.score for f in faces), default=0.0) * 100, 1), "faces": len(faces),
                "face_scores": [round(f.score * 100, 1) for f in faces],
                "boxes_px": [[int(round(v * to_original)) for v in f.box] for f in faces]}
    return ([_timed(d.info, lambda d=d: run(d), role=_role(d.info, registry)) for d in registry.detectors]
            + _missing(registry, "detection"))


def score_landmarker(registry: ModelRegistry, run) -> list[ModelScore]:
    """Report the landmarker run made during the face checks (not re-run)."""
    info = registry.landmarker.info
    if run is None or run.note:
        return [_base(info, role="primary", note=run.note if run else "Not run.")]
    if run.points is None:
        return [_base(info, role="primary", landmark_points=0, time_ms=run.time_ms,
                      note="No landmarks found on the primary face.")]
    return [_base(info, role="primary", landmark_points=len(run.points), time_ms=run.time_ms)]


def score_recognisers(ref_bgr, ref_face: Face, cand_bgr, cand_face: Face,
                      registry: ModelRegistry, steepness: float) -> list[ModelScore]:
    def run(rec):
        cos = float(np.dot(rec.embed(ref_bgr, ref_face), rec.embed(cand_bgr, cand_face)))
        return {"confidence": similarity_confidence(cos, rec.threshold, steepness),
                "cosine_similarity": round(cos, 4), "threshold": rec.threshold}
    return ([_timed(r.info, lambda r=r: run(r), role=_role(r.info, registry)) for r in registry.recognisers]
            + _missing(registry, "similarity"))


def _timed(info: ModelInfo, fn: Callable[[], dict], role: str = "comparison") -> ModelScore:
    start = time.perf_counter()
    try:
        fields = fn()
    except Exception as e:        # one model failing must not break the response
        fields = {"error": str(e)[:200]}
    return _base(info, role=role, time_ms=round((time.perf_counter() - start) * 1000), **fields)


def _missing(registry: ModelRegistry, task: str) -> list[ModelScore]:
    return [_base(info, available=False, error=f"Not installed ({why})")
            for info, why in registry.unavailable_infos(task)]


def _base(info: ModelInfo, **fields) -> ModelScore:
    return ModelScore(model=info.key, display_name=info.display_name, task=info.task, licence=info.licence,
                      licence_name=info.licence_name, licence_url=info.licence_url,
                      licence_note=info.licence_note, **fields)
