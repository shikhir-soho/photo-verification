"""Loads every model once at start-up and hands them out. Missing optional models are recorded,
not fatal. Model objects are not thread-safe, so callers hold `lock` while using them."""

from __future__ import annotations

import logging
import threading

from api.config import Settings
from api.ml.base import Detector, ModelUnavailable, Recogniser
from api.ml.catalogue import CATALOGUE
from api.ml.detectors import MediaPipeDetector, YuNetDetector
from api.ml.landmarks import MediaPipeFaceLandmarker
from api.ml.recognisers import ALL_RECOGNISERS

log = logging.getLogger(__name__)


class ModelRegistry:
    def __init__(self, settings: Settings):
        self.lock = threading.Lock()
        self.unavailable: dict[str, str] = {}

        # Required: primary detector, landmarks, decision recogniser
        self.primary_detector: Detector = YuNetDetector(settings.models_dir)
        self.landmarker = MediaPipeFaceLandmarker(settings.models_dir)

        optional = settings.comparison_models
        self.detectors: list[Detector] = [self.primary_detector]
        if optional:
            self._try(lambda: MediaPipeDetector(settings.models_dir), "MediaPipe", self.detectors)

        self.recognisers: list[Recogniser] = []
        for cls in ALL_RECOGNISERS:
            if cls.info.key == settings.decision_model:
                self.recognisers.append(cls(settings.models_dir))      # required: let it raise
            elif optional:
                self._try(lambda c=cls: c(settings.models_dir), cls.info.key, self.recognisers)
        self.decision = next(r for r in self.recognisers if r.info.key == settings.decision_model)
        _ensure_commercially_licensed([*self.detectors, self.landmarker, *self.recognisers])

    def _try(self, factory, key: str, bucket: list):
        try:
            bucket.append(factory())
        except ModelUnavailable as e:
            self.unavailable[key] = str(e)
            log.info("Model %s not available: %s", key, e)

    @property
    def loaded_keys(self) -> list[str]:
        return [m.info.key for m in (*self.detectors, self.landmarker, *self.recognisers)]

    def unavailable_infos(self, task: str):
        return [(CATALOGUE[k], why) for k, why in self.unavailable.items() if CATALOGUE[k].task == task]


def _ensure_commercially_licensed(models) -> None:
    """Guard: the service only runs models whose licence allows commercial use."""
    blocked = [m.info.key for m in models if not m.info.commercial_use]
    if blocked:
        raise RuntimeError(f"Models without a commercial-use licence are not allowed: {blocked}")
