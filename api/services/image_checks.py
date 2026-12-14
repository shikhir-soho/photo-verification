"""Stage 1 - image checks. Pure pixel/metadata checks: NO models are called here."""

from __future__ import annotations

import math

from api.config import Settings
from api.domain import metrics as m
from api.domain.checks import CheckCollector, StageReport
from api.services.image_io import ImageData, ImageDecodeError, decode_image


def run_image_checks(data: bytes, settings: Settings) -> tuple[StageReport, ImageData | None]:
    t, c = settings.thresholds, CheckCollector("image_checks", settings)

    try:
        img = decode_image(data, t.max_working_side_px)
    except ImageDecodeError as e:
        c.add("image_readable", False, "no", "a readable image file", str(e))
        return c.report(), None
    c.add("image_readable", True, "yes", "a readable image file")
    c.add("image_format", img.format in settings.allowed_formats, img.format,
          f"one of {', '.join(settings.allowed_formats)}", "Unsupported image format.")

    w, h = img.original_size
    mp = w * h / 1e6
    short = [label for label, ok in (("width", w >= t.image_min_width_px), ("height", h >= t.image_min_height_px),
                                     ("megapixels", mp >= t.image_min_megapixels)) if not ok]
    c.add("image_resolution", not short, f"{w}x{h} ({mp:.2f} MP)",
          f">= {t.image_min_width_px}x{t.image_min_height_px} and >= {t.image_min_megapixels} MP",
          f"Image resolution is too low ({', '.join(short)}).")
    if t.print_width_mm:
        need_px = math.ceil(t.effective_ppi_min * t.print_width_mm / 25.4)
        c.add("effective_ppi", w / (t.print_width_mm / 25.4) >= t.effective_ppi_min,
              round(w / (t.print_width_mm / 25.4)),
              f">= {t.effective_ppi_min} PPI at {t.print_width_mm} mm wide (>= {need_px} px)",
              "Not enough pixels for a sharp print at the target size.")
    ppi = img.embedded_ppi
    # embedded_ppi_min = 0 turns the check off (passes even when the file has no PPI metadata)
    c.add("embedded_ppi", t.embedded_ppi_min <= 0 or (ppi is not None and min(ppi) >= t.embedded_ppi_min),
          "none" if ppi is None else round(min(ppi)), f">= {t.embedded_ppi_min} (file metadata)",
          "No/low PPI in file metadata - only matters for print.")

    gray = m.to_gray(img.bgr)
    c.range("image_brightness", m.brightness(gray), t.image_brightness_min, t.image_brightness_max,
            "Image is too dark or too bright.")
    c.at_least("image_contrast", m.contrast(gray), t.image_contrast_min, message="Image looks flat / low contrast.")
    c.at_least("image_sharpness", m.sharpness(gray, 512), t.image_sharpness_min,
               message="Whole image looks soft (a blurred background alone is fine).")
    c.at_most("image_noise", m.noise_sigma(gray), t.image_noise_max, message="Grainy / low-light image.")
    c.at_least("colourfulness", m.colourfulness(img.bgr), t.colourfulness_min, message="Image looks black & white.")
    return c.report(), img
