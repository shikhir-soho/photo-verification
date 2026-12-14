"""Pure pixel measurements shared by the whole-image and face-region checks."""

from __future__ import annotations

import math

import cv2
import numpy as np


def to_gray(bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr


def sharpness(gray: np.ndarray, size: int = 160) -> float:
    """Variance of the Laplacian on a fixed-size copy (comparable across image sizes)."""
    g = cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(g, cv2.CV_64F).var())


def brightness(gray: np.ndarray) -> float:
    return float(gray.mean())


def contrast(gray: np.ndarray) -> float:
    return float(gray.std())


def clipped_pct(gray: np.ndarray) -> float:
    return 100.0 * float(((gray <= 5) | (gray >= 250)).mean())


def lighting_balance(gray: np.ndarray) -> float:
    half = gray.shape[1] // 2
    a, b = gray[:, :half].mean(), gray[:, half:].mean()
    return float(abs(a - b) / max(a + b, 1e-6) * 2)


def colourfulness(bgr: np.ndarray) -> float:
    """Hasler & Suesstrunk colourfulness."""
    b, g, r = cv2.split(bgr.astype(np.float32))
    rg, yb = r - g, 0.5 * (r + g) - b
    return math.hypot(rg.std(), yb.std()) + 0.3 * math.hypot(rg.mean(), yb.mean())


def noise_sigma(gray: np.ndarray) -> float:
    """Immerkaer fast noise estimate."""
    h, w = gray.shape
    if h < 3 or w < 3:
        return 0.0
    k = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)
    conv = cv2.filter2D(gray.astype(np.float32), -1, k)
    return float(np.abs(conv).sum() * math.sqrt(0.5 * math.pi) / (6 * (w - 2) * (h - 2)))


def roi(img: np.ndarray, x0, y0, x1, y1):
    H, W = img.shape[:2]
    x0, y0, x1, y1 = int(max(0, x0)), int(max(0, y0)), int(min(W, x1)), int(min(H, y1))
    return img[y0:y1, x0:x1] if x1 > x0 + 1 and y1 > y0 + 1 else None
