"""Shared ML types: faces, model protocols, alignment helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import cv2
import numpy as np

from api.ml.catalogue import ModelInfo


@dataclass(frozen=True)
class Face:
    score: float                         # detector confidence 0-1
    box: tuple[float, float, float, float]   # x, y, w, h (working-image pixels)
    landmarks5: np.ndarray | None = None     # (5, 2): image-left eye, image-right eye, nose, mouth L, mouth R
    raw: np.ndarray | None = None            # detector-native row (YuNet: 15 values, used by SFace)

    @property
    def area(self) -> float:
        return self.box[2] * self.box[3]


class Detector(Protocol):
    info: ModelInfo
    def detect(self, bgr: np.ndarray) -> list[Face]: ...


class Recogniser(Protocol):
    info: ModelInfo
    threshold: float                      # cosine similarity that maps to confidence 50
    def embed(self, bgr: np.ndarray, face: Face) -> np.ndarray: ...


class ModelUnavailable(RuntimeError):
    """Raised by a model constructor when its weights or runtime are missing."""


# Standard 112x112 five-point alignment template (same landmark order as YuNet)
ALIGN_TEMPLATE_112 = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                             [41.5493, 92.3655], [70.7299, 92.2041]], dtype=np.float32)


def align_face(bgr: np.ndarray, face: Face, size: int = 112) -> np.ndarray:
    dst = ALIGN_TEMPLATE_112 * (size / 112.0)
    M, _ = cv2.estimateAffinePartial2D(face.landmarks5.astype(np.float32), dst, method=cv2.LMEDS)
    return cv2.warpAffine(bgr, M, (size, size), borderValue=0)


def l2_normalise(v) -> np.ndarray:
    v = np.asarray(v, np.float32).reshape(-1)
    return v / (np.linalg.norm(v) + 1e-9)


def require_file(path) -> str:
    import os
    if not os.path.isfile(path):
        raise ModelUnavailable(f"model file missing: {os.path.basename(path)}")
    return str(path)
