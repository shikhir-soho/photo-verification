"""MediaPipe Face Landmarker (478 points incl. eyelids/iris), via the MediaPipe Tasks API.

Replaces the legacy Face Mesh solution (`mp.solutions.face_mesh`), which newer mediapipe
releases no longer ship. Same 478-point topology, so the indices below are unchanged.
Weights: models/face_landmarker.task (downloaded by download_models.sh).
"""

from __future__ import annotations

import os

import cv2
import numpy as np

from api.ml.base import Face, ModelUnavailable, require_file
from api.ml.catalogue import CATALOGUE

MODEL_FILE = "face_landmarker.task"

# Face landmark indices (478-point face mesh topology)
EYE_R_CONTOUR = [33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7]
EYE_L_CONTOUR = [362, 398, 384, 385, 386, 387, 388, 466, 263, 249, 390, 373, 374, 380, 381, 382]
EYE_R_EAR = (33, 160, 158, 133, 153, 144)
EYE_L_EAR = (362, 385, 387, 263, 373, 380)
CHEEKS = (205, 425)
BROWS = (105, 334)
FOREHEAD_TOP = 10


class MediaPipeFaceLandmarker:
    info = CATALOGUE["FaceMesh"]

    def __init__(self, models_dir: str):
        path = require_file(os.path.join(models_dir, MODEL_FILE))
        try:
            import mediapipe as mp
            from mediapipe.tasks.python import BaseOptions
            from mediapipe.tasks.python.vision import FaceLandmarker, FaceLandmarkerOptions, RunningMode
        except (ImportError, AttributeError) as e:
            raise ModelUnavailable(f"mediapipe could not be loaded ({type(e).__name__}: {e})") from e
        self._mp = mp
        self._landmarker = FaceLandmarker.create_from_options(FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=path), running_mode=RunningMode.IMAGE,
            num_faces=1, min_face_detection_confidence=0.3, min_face_presence_confidence=0.3))

    def landmarks(self, bgr: np.ndarray, face: Face) -> np.ndarray | None:
        """Run on a padded crop around ONE face and map the 478 points back."""
        H, W = bgr.shape[:2]
        x, y, w, h = face.box
        pad = 0.6 * max(w, h)
        x0, y0 = int(max(0, x - pad)), int(max(0, y - pad))
        x1, y1 = int(min(W, x + w + pad)), int(min(H, y + h + pad))
        crop = bgr[y0:y1, x0:x1]
        rgb = np.ascontiguousarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        res = self._landmarker.detect(self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb))
        if not res.face_landmarks:
            return None
        ch, cw = crop.shape[:2]
        return np.array([[p.x * cw + x0, p.y * ch + y0] for p in res.face_landmarks[0]], np.float32)
