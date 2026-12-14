"""Decode uploaded bytes into an in-memory image. Nothing is written to disk."""

from __future__ import annotations

import io
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError


@dataclass(frozen=True)
class ImageData:
    bgr: np.ndarray                     # working copy (downscaled to max_working_side_px)
    original_size: tuple[int, int]      # (width, height) of the uploaded file
    scale: float                        # working / original
    format: str | None                  # JPEG, PNG, ...
    embedded_ppi: tuple[float, float] | None

    @property
    def to_original(self) -> float:
        return 1.0 / self.scale


class ImageDecodeError(ValueError):
    pass


def decode_image(data: bytes, max_side: int) -> ImageData:
    try:
        with Image.open(io.BytesIO(data)) as im:
            fmt = im.format
            ppi = _embedded_ppi(im)
            im = ImageOps.exif_transpose(im).convert("RGB")      # honour phone rotation
            bgr = cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)
    except (UnidentifiedImageError, OSError, ValueError) as e:
        raise ImageDecodeError("File is not a readable image.") from e

    h, w = bgr.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    if scale < 1:
        bgr = cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return ImageData(bgr=bgr, original_size=(w, h), scale=scale, format=fmt, embedded_ppi=ppi)


def _embedded_ppi(im: Image.Image):
    dpi = im.info.get("dpi")
    if dpi and dpi[0]:
        return float(dpi[0]), float(dpi[1])
    exif = im.getexif()
    x, y, unit = exif.get(282), exif.get(283), exif.get(296, 2)
    if x and y:
        f = 2.54 if unit == 3 else 1.0           # unit 3 = per centimetre
        return float(x) * f, float(y) * f
    return None
