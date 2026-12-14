"""Face recognisers: turn an aligned face into a normalised embedding.
Only commercially usable models are included (see app/ml/catalogue.py)."""

from __future__ import annotations

import os

import cv2
import numpy as np

from api.ml.base import Face, ModelUnavailable, align_face, l2_normalise, require_file
from api.ml.catalogue import CATALOGUE


class SFaceRecogniser:
    info = CATALOGUE["SFace"]
    threshold = 0.363                       # OpenCV published operating point

    def __init__(self, models_dir: str):
        path = require_file(os.path.join(models_dir, "face_recognition_sface_2021dec.onnx"))
        self._rec = cv2.FaceRecognizerSF.create(path, "")

    def embed(self, bgr: np.ndarray, face: Face) -> np.ndarray:
        return l2_normalise(self._rec.feature(self._rec.alignCrop(bgr, face.raw)))


class AuraFaceRecogniser:
    """ArcFace-style ONNX model: 112x112 aligned RGB face -> 512-d embedding."""
    info = CATALOGUE["AuraFace"]
    filename = "auraface_glintr100.onnx"    # fal/AuraFace-v1 glintr100.onnx, renamed
    threshold = 0.30                        # starting point - calibrate on your own photos

    def __init__(self, models_dir: str):
        path = require_file(os.path.join(models_dir, self.filename))
        try:
            import onnxruntime as ort
        except ImportError as e:
            raise ModelUnavailable("python package missing: onnxruntime") from e
        providers = [p for p in ("CoreMLExecutionProvider", "CPUExecutionProvider")
                     if p in ort.get_available_providers()]
        self._sess = ort.InferenceSession(path, providers=providers)
        self._input = self._sess.get_inputs()[0].name
        self._mean, self._std = _input_norm(path)

    def embed(self, bgr: np.ndarray, face: Face) -> np.ndarray:
        blob = cv2.dnn.blobFromImage(align_face(bgr, face, 112), 1 / self._std, (112, 112),
                                     (self._mean,) * 3, swapRB=True)
        return l2_normalise(self._sess.run(None, {self._input: blob})[0])


def _input_norm(path: str) -> tuple[float, float]:
    """InsightFace-style rule: graphs starting with Sub+Mul normalise their own input."""
    try:
        import onnx
        ops = {n.op_type for n in onnx.load(path, load_external_data=False).graph.node[:8]}
        if {"Sub", "Mul"} <= ops:
            return 0.0, 1.0
    except Exception:
        pass
    return 127.5, 127.5


ALL_RECOGNISERS = (SFaceRecogniser, AuraFaceRecogniser)
