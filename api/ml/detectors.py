"""Face detectors. YuNet is the primary detector used for validation; others are for comparison."""

from __future__ import annotations

import os

import cv2
import numpy as np

from api.ml.base import Face, ModelUnavailable, require_file
from api.ml.catalogue import CATALOGUE


class YuNetDetector:
    info = CATALOGUE["YuNet"]

    def __init__(self, models_dir: str):
        path = require_file(os.path.join(models_dir, "face_detection_yunet_2023mar.onnx"))
        self._det = cv2.FaceDetectorYN.create(path, "", (320, 320), 0.6, 0.3, 50)

    def detect(self, bgr: np.ndarray) -> list[Face]:
        h, w = bgr.shape[:2]
        self._det.setInputSize((w, h))
        _, rows = self._det.detect(bgr)
        if rows is None:
            return []
        return [Face(float(r[14]), tuple(float(v) for v in r[:4]), r[4:14].reshape(5, 2).copy(), r.copy())
                for r in rows]


class MediaPipeDetector:
    """BlazeFace short-range via the MediaPipe Tasks API (the legacy full-range solution was
    removed from mediapipe). Weights: models/blaze_face_short_range.tflite."""
    info = CATALOGUE["MediaPipe"]
    MODEL_FILE = "blaze_face_short_range.tflite"

    def __init__(self, models_dir: str):
        path = require_file(os.path.join(models_dir, self.MODEL_FILE))
        try:
            import mediapipe as mp
            from mediapipe.tasks.python import BaseOptions
            from mediapipe.tasks.python.vision import FaceDetector, FaceDetectorOptions, RunningMode
        except (ImportError, AttributeError) as e:
            raise ModelUnavailable(f"mediapipe could not be loaded ({type(e).__name__}: {e})") from e
        self._mp = mp
        self._det = FaceDetector.create_from_options(FaceDetectorOptions(
            base_options=BaseOptions(model_asset_path=path), running_mode=RunningMode.IMAGE,
            min_detection_confidence=0.5))

    def detect(self, bgr: np.ndarray) -> list[Face]:
        rgb = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        res = self._det.detect(self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb))
        faces = []
        for d in res.detections or []:
            b = d.bounding_box
            score = d.categories[0].score if d.categories else 0.0
            faces.append(Face(float(score), (float(b.origin_x), float(b.origin_y), float(b.width), float(b.height))))
        return faces
