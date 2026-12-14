"""Stage 2 - face checks. Uses the primary detector (YuNet) and Face Landmarker landmarks.
Only called after stage 1 has passed. Caller must hold the model registry lock."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import cv2
import numpy as np

from api.config import Settings, Thresholds
from api.domain import metrics as m
from api.domain.checks import CheckCollector, StageReport
from api.ml import landmarks as L
from api.ml.base import Face
from api.ml.registry import ModelRegistry
from api.services.image_io import ImageData


@dataclass
class LandmarkRun:
    points: np.ndarray | None = None     # landmarks on the primary face (None = not found / not run)
    time_ms: int | None = None
    note: str | None = None              # why the landmarker was not run


@dataclass
class FaceAnalysis:
    report: StageReport
    faces: list[Face]
    primary: Face | None
    landmarks: LandmarkRun | None = None


def run_face_checks(img: ImageData, registry: ModelRegistry, settings: Settings) -> FaceAnalysis:
    t, c = settings.thresholds, CheckCollector("face_checks", settings)
    faces = registry.primary_detector.detect(img.bgr)

    if not c.add("face_detected", bool(faces), len(faces), ">= 1 face", "No face found."):
        return FaceAnalysis(c.report(), faces, None, LandmarkRun(note="No face found."))

    primary = _primary_face(faces, img, t, c)
    _check_size_and_framing(primary, img, t, c)
    landmarks = _check_eyes_and_accessories(primary, img, registry, t, c)
    _check_pose(primary, t, c)
    _check_face_quality(primary, img, t, c)
    return FaceAnalysis(c.report(), faces, primary, landmarks)


# ---------------------------------------------------------------------------
def rank_faces(faces: list[Face], W: int, H: int) -> list[tuple[float, Face]]:
    """Prominence = size (60%) + closeness to centre (25%) + detector score (15%)."""
    biggest = max(f.area for f in faces)

    def prominence(f: Face) -> float:
        x, y, w, h = f.box
        dist = math.hypot((x + w / 2) / W - 0.5, (y + h / 2) / H - 0.5) / 0.7071
        return 0.60 * f.area / biggest + 0.25 * (1 - min(1.0, dist)) + 0.15 * f.score

    return sorted(((prominence(f), f) for f in faces), key=lambda p: p[0], reverse=True)


def _primary_face(faces, img: ImageData, t: Thresholds, c: CheckCollector) -> Face:
    H, W = img.bgr.shape[:2]
    ranked = rank_faces(faces, W, H)
    biggest = max(f.area for f in faces)
    significant = [r for r in ranked if r[1].area >= t.significant_face_ratio * biggest]
    if len(significant) > 1:
        ratio = significant[0][0] / max(significant[1][0], 1e-6)
        c.add("primary_face_clear", ratio >= t.primary_dominance_min, ratio,
              f"primary prominence >= {t.primary_dominance_min}x next face",
              "Several faces of similar size - no clear main subject.")
    else:
        c.add("primary_face_clear", True, 1, "one significant face")
    c.add("other_faces_present", len(faces) == 1, len(faces) - 1, "0 other faces",
          f"{len(faces) - 1} other face(s) in the photo - the primary face was assessed.")
    primary = ranked[0][1]
    c.at_least("detector_confidence", primary.score, t.detector_score_min,
               message="Low detector score - face may be covered, masked or heavily filtered.")
    return primary


def _check_size_and_framing(f: Face, img: ImageData, t: Thresholds, c: CheckCollector):
    H, W = img.bgr.shape[:2]
    x, y, w, h = f.box
    c.at_least("face_size", min(w, h) * img.to_original, t.face_min_side_px, " px", "Face is too small.")
    c.at_least("eye_distance", _eye_distance(f) * img.to_original, t.eye_distance_min_px, " px",
               "Face is too small - eyes too close together in pixels.")
    c.range("face_area_ratio", (w * h) / (W * H), t.face_area_ratio_min, t.face_area_ratio_max,
            "Too small = too far away; too large = cropped too tight.")
    c.at_most("face_centered", max(abs((x + w / 2) / W - 0.5), abs((y + h / 2) / H - 0.5)),
              t.face_center_offset_max, message="Face is off-centre.")
    mgn = t.face_edge_margin_min
    inside = x >= mgn * W and y >= mgn * H and x + w <= (1 - mgn) * W and y + h <= (1 - mgn) * H
    c.add("face_not_cropped", inside, "yes" if inside else "no", f"face box >= {mgn:.0%} from every edge",
          "Face touches the edge of the photo.")


def _eye_distance(f: Face) -> float:
    return float(np.linalg.norm(f.landmarks5[0] - f.landmarks5[1]))


def _check_eyes_and_accessories(f: Face, img: ImageData, registry, t: Thresholds, c: CheckCollector) -> LandmarkRun:
    if _eye_distance(f) < t.detail_eye_distance_min_px:
        c.add("eyes_open", False, "face too small", "face large enough to inspect the eyes",
              "Face too small to verify eyes / accessories.")
        return LandmarkRun(note="Not run: face too small (detail_eye_distance_min_px).")
    start = time.perf_counter()
    lm = registry.landmarker.landmarks(img.bgr, f)
    run = LandmarkRun(lm, round((time.perf_counter() - start) * 1000))
    if lm is None:
        c.add("face_fully_visible", False, "no landmarks", "face landmarks located",
              "Face too occluded to analyse.")
        return run

    H, W = img.bgr.shape[:2]
    inside = float(np.mean((lm[:, 0] >= 0) & (lm[:, 0] < W) & (lm[:, 1] >= 0) & (lm[:, 1] < H)))
    c.at_least("face_fully_visible", inside, t.landmarks_inside_min,
               message="Part of the face (chin, jaw or forehead) is outside the photo.")

    lab = cv2.cvtColor(img.bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab[..., 0] *= 100.0 / 255.0
    cheek = _cheek_colour(lab, lm)
    eyes = [_eye_measures(lab, lm, contour, cheek[0]) for contour in (L.EYE_R_CONTOUR, L.EYE_L_CONTOUR)] \
        if cheek is not None and cheek[0] > 1 else []

    # Sunglasses
    sunglasses = False
    if eyes:
        lens, white = float(np.mean([e[0] for e in eyes])), min(e[1] for e in eyes)
        sunglasses = lens < t.sunglasses_certain_ratio or (lens < t.sunglasses_dark_ratio
                                                            and white < t.eye_white_share_min)
        c.add("no_sunglasses", not sunglasses, lens,
              f"eye-area / cheek brightness >= {t.sunglasses_certain_ratio} "
              f"(>= {t.sunglasses_dark_ratio} unless eye-white visible)",
              "Sunglasses or tinted glasses suspected - eyes not clearly visible.")

    # Eyes open
    if sunglasses:
        c.add("eyes_open", False, "not visible", "eyes visible and open", "Eyes hidden behind dark lenses.")
    else:
        ears = [_ear(lm, idx) for idx in (L.EYE_R_EAR, L.EYE_L_EAR)]
        whites = [e[1] for e in eyes] or [1.0, 1.0]
        closed = any(e < t.eye_open_ratio_min or (e < t.eye_uncertain_ratio and w < t.eye_white_share_min)
                     for e, w in zip(ears, whites))
        c.add("eyes_open", not closed, f"R={ears[0]:.2f} L={ears[1]:.2f}",
              f"eye ratio >= {t.eye_open_ratio_min} each eye", "One or both eyes appear closed.")

    # Hat / headwear
    if cheek is not None:
        brow_y = float(min(lm[L.BROWS[0], 1], lm[L.BROWS[1], 1]))
        top_y = float(lm[L.FOREHEAD_TOP, 1])
        d = brow_y - top_y
        fh = m.roi(lab, lm[L.BROWS[0], 0], top_y + 0.2 * d, lm[L.BROWS[1], 0], brow_y - 0.15 * d)
        skin = float(np.mean(np.linalg.norm(fh.reshape(-1, 3) - cheek, axis=1) <= t.skin_colour_distance)) \
            if fh is not None and d > 4 else 0.0
        c.add("no_hat_or_headwear", skin >= t.forehead_skin_min, skin,
              f">= {t.forehead_skin_min:.0%} of forehead is visible skin",
              "Forehead covered - hat, cap, headwear (or hair) over the forehead.")
    return run


def _ear(lm, idx) -> float:
    p1, p2, p3, p4, p5, p6 = (lm[i] for i in idx)
    return float((np.linalg.norm(p2 - p6) + np.linalg.norm(p3 - p5)) / (2 * np.linalg.norm(p1 - p4) + 1e-6))


def _cheek_colour(lab, lm):
    s = 0.25 * np.linalg.norm(lm[33] - lm[133])
    patches = [r.reshape(-1, 3) for p in (lm[i] for i in L.CHEEKS)
               if (r := m.roi(lab, p[0] - s, p[1] - s, p[0] + s, p[1] + s)) is not None]
    return np.median(np.vstack(patches), 0) if patches else None


def _eye_measures(lab, lm, contour, cheek_l) -> tuple[float, float]:
    pts = lm[contour]
    (x0, y0), (x1, y1) = pts.min(0), pts.max(0)
    bw = x1 - x0
    box = m.roi(lab, x0 - 0.25 * bw, y0 - 0.25 * bw, x1 + 0.25 * bw, y1 + 0.25 * bw)
    lens = float(np.median(box[..., 0])) / cheek_l if box is not None else 1.0
    mask = np.zeros(lab.shape[:2], np.uint8)
    cv2.fillPoly(mask, [pts.astype(np.int32)], 255)
    inside = lab[..., 0][mask > 0]
    return lens, float(np.mean(inside > 0.75 * cheek_l)) if inside.size else 0.0


def _check_pose(f: Face, t: Thresholds, c: CheckCollector):
    re, le, nose, mr, ml = f.landmarks5
    roll = (math.degrees(math.atan2(le[1] - re[1], le[0] - re[0])) + 90) % 180 - 90
    d_r, d_l = np.linalg.norm(nose - re), np.linalg.norm(nose - le)
    yaw = (d_l - d_r) / max(d_l + d_r, 1e-6)
    eye_y, mouth_y = (re[1] + le[1]) / 2, (mr[1] + ml[1]) / 2
    pitch = (nose[1] - eye_y) / max(mouth_y - eye_y, 1e-6)
    c.add("head_roll", abs(roll) <= t.roll_max_deg, roll, f"|roll| <= {t.roll_max_deg} deg", "Head is tilted.")
    c.add("head_yaw", abs(yaw) <= t.yaw_asymmetry_max, yaw, f"|yaw| <= {t.yaw_asymmetry_max}",
          "Face should look at the camera.")
    c.range("head_pitch", pitch, t.pitch_ratio_min, t.pitch_ratio_max, "Head tilted up or down.")


def _check_face_quality(f: Face, img: ImageData, t: Thresholds, c: CheckCollector):
    x, y, w, h = f.box
    gray = m.to_gray(m.roi(img.bgr, x, y, x + w, y + h))
    c.at_least("face_sharpness", m.sharpness(gray), t.face_sharpness_min,
               message="Face is blurry, out of focus or motion-blurred.")
    c.range("face_brightness", m.brightness(gray), t.face_brightness_min, t.face_brightness_max,
            "Face is too dark or too bright.")
    c.at_least("face_contrast", m.contrast(gray), t.face_contrast_min, message="Face looks flat / low contrast.")
    c.at_most("exposure_clipping", m.clipped_pct(gray), t.clipped_pct_max, "%",
              "Blown highlights or crushed shadows on the face.")
    c.at_most("lighting_balance", m.lighting_balance(gray), t.lighting_balance_max,
              message="Strong shadow on one side of the face.")
