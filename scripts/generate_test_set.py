#!/usr/bin/env python3
"""Generate a labelled test set for /face_detection and /face_similarity from your own source photos.

Point it at a folder of photos you are allowed to use for testing (a consented set, licensed images
or another set you already hold). It does not download anything. Each source photo is turned into
passing and failing variants of every check, plus same-person / different-person pairs.

    python3 scripts/generate_test_set.py --source <folder> --output test_sets/run1 --total 2000

Source layout - either works:
    <source>/<person>/<photo>.jpg              one folder per person (best: 2+ photos each)
    <source>/<any folder>/<person>__<anything>.jpg   person name before "__"
    <source>/<person>_0001.jpg                  person name before a trailing _NNNN
Photos of the same person are needed for genuine match pairs. Balance the source across ethnicities,
regions, ages and genders yourself: the script spreads the variants evenly over people, but it can't
add diversity the source doesn't have (and it never tries to infer anyone's ethnicity).

Output:
    <output>/single/<variant>/<file>    -> run scripts/batch_face_detection.py --images <output>/single
    <output>/single/manifest.csv        expected status + the check each variant targets
    <output>/pairs/<pair_id>/reference.jpg, candidate.jpg
    <output>/pairs/pairs.csv            expected PASSED / FAILED / INVALID per pair

"Expected" is what each variant is designed to trigger under the default etl/config.ini. Treat it
as a guide: a borderline variant can land on the other side of a threshold, and low-resolution
sources (e.g. 250 px) are upscaled for the "good" variants, which can soften them.
"""

from __future__ import annotations

import argparse
import configparser
import csv
import random
import re
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
BASE_MIN_SIDE = 900          # "good" images are upscaled to at least this (default min is 600 px)

# =====================================================================================
# VARIANTS - (name, target check, level). level "fail" = designed to fail the target check,
# "pass" = a milder version of the same change that should still pass it.
# Share of the single-image set per variant is equal unless weighted here.
# =====================================================================================
VARIANTS = [
    ("good", None, "pass"), ("good_mirror", None, "pass"), ("good_png", None, "pass"),
    ("good_webp", None, "pass"),
    ("blur_mild", "face_sharpness", "pass"), ("blur_strong", "face_sharpness", "fail"),
    ("motion_blur", "face_sharpness", "fail"),
    ("lowres_ok", "image_resolution", "pass"), ("lowres_small", "image_resolution", "fail"),
    ("dark_mild", "face_brightness", "pass"), ("dark_strong", "face_brightness", "fail"),
    ("bright_mild", "face_brightness", "pass"), ("bright_strong", "face_brightness", "fail"),
    ("low_contrast", "face_contrast", "fail"), ("greyscale", "colourfulness", "fail"),
    ("noise_mild", "image_noise", "pass"), ("noise_strong", "image_noise", "fail"),
    ("uneven_light", "lighting_balance", "fail"), ("overexposed", "exposure_clipping", "fail"),
    ("rotate_mild", "head_roll", "pass"), ("rotate_strong", "head_roll", "fail"),
    ("crop_cut", "face_not_cropped", "fail"), ("off_centre_mild", "face_centered", "pass"),
    ("off_centre_strong", "face_centered", "fail"),
    ("tiny_face", "face_size", "fail"), ("small_face_ok", "face_size", "pass"),
    ("two_people", "primary_face_clear", "fail"), ("person_in_background", "other_faces_present", "fail"),
    ("no_face", "face_detected", "fail"),
    ("sunglasses", "no_sunglasses", "fail"), ("hat", "no_hat_or_headwear", "fail"),
    ("unsupported_format", "image_format", "fail"), ("corrupt_file", "image_readable", "fail"),
]

# Pair mix for /face_similarity (shares of --pairs)
PAIR_MIX = {"same_person": 0.35, "same_person_degraded": 0.15, "different_person": 0.40, "invalid_candidate": 0.10}
# =====================================================================================


def load_policy(config_path: Path) -> tuple[set[str], set[str]]:
    cp = configparser.ConfigParser()
    cp.read(config_path)
    split = lambda v: {s.strip() for s in v.replace("\n", " ").split(",") if s.strip()}
    return split(cp["DEFAULT"]["blocking_checks"]), split(cp["DEFAULT"]["alert_checks"])


def expected_status(check: str | None, level: str, blocking: set[str]) -> str:
    return "INVALID" if (level == "fail" and check in blocking) else "VALID"


# ---- source photos ------------------------------------------------------------------------
def person_of(path: Path, source: Path) -> str:
    stem = path.stem
    if "__" in stem:                                   # <person>__<anything>
        return stem.split("__")[0]
    if path.parent != source:                          # <person>/<photo>
        return path.parent.relative_to(source).parts[-1]
    return re.sub(r"[_-]?\d+$", "", stem) or stem     # <person>_0001


def load_sources(source: Path, detector) -> dict[str, list[tuple[Path, np.ndarray, np.ndarray]]]:
    people: dict[str, list] = defaultdict(list)
    files = sorted(p for p in source.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
    skipped = 0
    for p in files:
        img = cv2.imread(str(p))
        if img is None:
            skipped += 1
            continue
        img = upscale(img, BASE_MIN_SIDE)
        face = main_face(detector, img)
        if face is None:                       # need exactly one clear face to build variants from
            skipped += 1
            continue
        people[person_of(p, source)].append((p, img, face))
    print(f"Sources: {sum(map(len, people.values()))} usable photos of {len(people)} people "
          f"({skipped} skipped: unreadable or no single clear face)")
    return people


def upscale(img: np.ndarray, min_side: int) -> np.ndarray:
    h, w = img.shape[:2]
    s = min_side / min(h, w)
    return cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC) if s > 1 else img


def main_face(detector, img: np.ndarray) -> np.ndarray | None:
    h, w = img.shape[:2]
    detector.setInputSize((w, h))
    _, rows = detector.detect(img)
    if rows is None:
        return None
    rows = sorted(rows, key=lambda r: r[2] * r[3], reverse=True)
    if len(rows) > 1 and rows[1][2] * rows[1][3] > 0.25 * rows[0][2] * rows[0][3]:
        return None
    return rows[0]          # x, y, w, h, 5 landmarks (re, le, nose, mouth r, mouth l), score


# ---- transforms ---------------------------------------------------------------------------
def adjust(img, alpha=1.0, beta=0.0):
    return np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)


def gamma(img, g):
    lut = np.clip(((np.arange(256) / 255.0) ** g) * 255, 0, 255).astype(np.uint8)
    return cv2.LUT(img, lut)


def rotate(img, deg):
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), deg, 1.0)
    return cv2.warpAffine(img, m, (w, h), borderMode=cv2.BORDER_REFLECT)


def place_on_canvas(img, scale, cx, cy, size=None):
    """Shrink img by `scale` and place its centre at (cx, cy) on a blurred-background canvas."""
    h, w = img.shape[:2]
    H, W = size or (h, w)
    canvas = cv2.resize(cv2.GaussianBlur(img, (0, 0), 25), (W, H))
    small = cv2.resize(img, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    sh, sw = small.shape[:2]
    x0, y0 = int(cx * W - sw / 2), int(cy * H - sh / 2)
    xa, ya, xb, yb = max(0, x0), max(0, y0), min(W, x0 + sw), min(H, y0 + sh)
    canvas[ya:yb, xa:xb] = small[ya - y0:yb - y0, xa - x0:xb - x0]
    return canvas


def sunglasses(img, f, rng):
    out = img.copy()
    re_, le = f[4:6], f[6:8]
    d = float(np.linalg.norm(le - re_))
    colour = tuple(int(c) for c in rng.integers(5, 35, 3))
    for e in (re_, le):
        cv2.ellipse(out, (int(e[0]), int(e[1])), (int(0.42 * d), int(0.30 * d)), 0, 0, 360, colour, -1, cv2.LINE_AA)
    cv2.line(out, (int(re_[0] + 0.4 * d), int(re_[1])), (int(le[0] - 0.4 * d), int(le[1])), colour,
             max(2, int(0.06 * d)), cv2.LINE_AA)
    return out


def hat(img, f, rng):
    out = img.copy()
    x, y, w, h = f[:4]
    eye_y = float(min(f[5], f[7]))
    d = float(np.linalg.norm(f[6:8] - f[4:6]))
    bottom = int(eye_y - 0.55 * d)
    colour = tuple(int(c) for c in rng.integers(20, 200, 3))
    cv2.rectangle(out, (int(x - 0.1 * w), int(max(0, y - 0.6 * h))), (int(x + 1.1 * w), bottom), colour, -1)
    cv2.ellipse(out, (int(x + w / 2), bottom), (int(0.75 * w), int(0.08 * h)), 0, 0, 360, colour, -1)
    return out


def no_face_scene(rng, size=(900, 900)):
    """Procedural scene with no people: gradient, shapes and texture."""
    h, w = size
    base = np.dstack([np.linspace(rng.integers(40, 120), rng.integers(120, 220), w)[None, :].repeat(h, 0)
                      for _ in range(3)]).astype(np.uint8)
    for _ in range(rng.integers(8, 20)):
        colour = tuple(int(c) for c in rng.integers(0, 255, 3))
        if rng.random() < 0.5:
            cv2.rectangle(base, tuple(int(v) for v in rng.integers(0, w, 2)), tuple(int(v) for v in rng.integers(0, w, 2)), colour, -1)
        else:
            cv2.circle(base, tuple(int(v) for v in rng.integers(0, w, 2)), int(rng.integers(10, 120)), colour, -1)
    noise = rng.normal(0, 6, base.shape)
    return np.clip(base + noise, 0, 255).astype(np.uint8)


def make_variant(name, img, f, rng, others):
    """Returns (image array or raw bytes, file extension)."""
    h, w = img.shape[:2]
    x, y, fw, fh = f[:4]
    if name == "good":
        return adjust(img, rng.uniform(0.95, 1.05)), ".jpg"
    if name == "good_mirror":
        return cv2.flip(img, 1), ".jpg"
    if name == "good_png":
        return img, ".png"
    if name == "good_webp":
        return img, ".webp"
    if name == "blur_mild":
        return cv2.GaussianBlur(img, (0, 0), 0.8), ".jpg"
    if name == "blur_strong":
        return cv2.GaussianBlur(img, (0, 0), rng.uniform(5, 9)), ".jpg"
    if name == "motion_blur":
        k = int(rng.integers(21, 41))
        kernel = np.zeros((k, k), np.float32)
        kernel[k // 2, :] = 1.0 / k
        return cv2.filter2D(img, -1, rotate(kernel, rng.uniform(0, 180))), ".jpg"
    if name == "lowres_ok":
        s = 680 / min(h, w)
        return cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), ".jpg"
    if name == "lowres_small":
        s = rng.uniform(200, 400) / min(h, w)
        return cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), ".jpg"
    if name == "dark_mild":
        return adjust(img, 0.8), ".jpg"
    if name == "dark_strong":
        return adjust(img, rng.uniform(0.12, 0.25)), ".jpg"
    if name == "bright_mild":
        return adjust(img, 1.1, 10), ".jpg"
    if name == "bright_strong":
        return adjust(img, 1.4, rng.uniform(90, 130)), ".jpg"
    if name == "low_contrast":
        return adjust(img, 0.25, 128 * 0.75), ".jpg"
    if name == "greyscale":
        return cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR), ".jpg"
    if name == "noise_mild":
        return np.clip(img + rng.normal(0, 4, img.shape), 0, 255).astype(np.uint8), ".jpg"
    if name == "noise_strong":
        return np.clip(img + rng.normal(0, rng.uniform(25, 40), img.shape), 0, 255).astype(np.uint8), ".png"
    if name == "uneven_light":
        ramp = np.linspace(0.25, 1.3, w)[None, :, None]
        if rng.random() < 0.5:
            ramp = ramp[:, ::-1]
        return np.clip(img * ramp, 0, 255).astype(np.uint8), ".jpg"
    if name == "overexposed":
        return gamma(adjust(img, 1.8, 40), 0.7), ".jpg"
    if name == "rotate_mild":
        return rotate(img, rng.choice([-1, 1]) * rng.uniform(4, 8)), ".jpg"
    if name == "rotate_strong":
        return rotate(img, rng.choice([-1, 1]) * rng.uniform(30, 50)), ".jpg"
    if name == "crop_cut":
        side = rng.choice(["top", "bottom", "left", "right"])
        cut = {"top": (int(y + 0.35 * fh), h, 0, w), "bottom": (0, int(y + 0.65 * fh), 0, w),
               "left": (0, h, int(x + 0.35 * fw), w), "right": (0, h, 0, int(x + 0.65 * fw))}[side]
        crop = img[cut[0]:cut[1], cut[2]:cut[3]]
        return upscale(crop, BASE_MIN_SIDE), ".jpg"
    fcx, fcy = (x + fw / 2) / w, (y + fh / 2) / h
    if name == "off_centre_mild":
        return place_on_canvas(img, 0.85, 0.5 + (0.5 - fcx) + rng.choice([-1, 1]) * 0.1, 0.5 + (0.5 - fcy), None), ".jpg"
    if name == "off_centre_strong":
        return place_on_canvas(img, 0.75, 0.5 + (0.5 - fcx) + rng.choice([-1, 1]) * 0.33, 0.5 + (0.5 - fcy), None), ".jpg"
    if name == "tiny_face":
        return place_on_canvas(img, rng.uniform(0.18, 0.28), 0.5, 0.5, (1200, 1200)), ".jpg"
    if name == "small_face_ok":
        return place_on_canvas(img, 0.75, 0.5, 0.5, None), ".jpg"
    if name in ("two_people", "person_in_background"):
        other = others[1]
        oh = img.shape[0]
        other = cv2.resize(other, (int(other.shape[1] * oh / other.shape[0]), oh))
        if name == "two_people":
            return upscale(np.hstack([img, other]), BASE_MIN_SIDE), ".jpg"
        bg = cv2.resize(other, (int(other.shape[1] * 0.3), int(oh * 0.3)))
        out = img.copy()
        corner = rng.choice([0, 1])
        bx = 10 if corner == 0 else w - bg.shape[1] - 10
        out[10:10 + bg.shape[0], bx:bx + bg.shape[1]] = bg
        return out, ".jpg"
    if name == "no_face":
        return no_face_scene(rng), ".jpg"
    if name == "sunglasses":
        return sunglasses(img, f, rng), ".jpg"
    if name == "hat":
        return hat(img, f, rng), ".jpg"
    if name == "unsupported_format":
        return img, ".tiff"
    if name == "corrupt_file":
        ok, buf = cv2.imencode(".jpg", img)
        data = buf.tobytes()
        return data[: len(data) // 8] + bytes(rng.integers(0, 255, 64, dtype=np.uint8)), ".jpg"
    raise ValueError(name)


def save(path: Path, data, ext: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(data, bytes):
        path.write_bytes(data)
        return
    params = [cv2.IMWRITE_JPEG_QUALITY, 92] if ext == ".jpg" else []
    ok, buf = cv2.imencode(ext, data, params)
    if not ok:
        raise RuntimeError(f"could not encode {path}")
    path.write_bytes(buf.tobytes())


# ---- main ---------------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--source", required=True, help="folder of source photos you're allowed to use")
    ap.add_argument("--output", default="test_sets/generated", help="output folder (relative to the repo root)")
    ap.add_argument("--total", type=int, default=2000, help="approximate number of images to create")
    ap.add_argument("--pairs", type=int, default=300, help="number of similarity pairs (2 images each)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--models-dir", default=str(REPO_ROOT / "models"))
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    random.seed(args.seed)
    source = Path(args.source).expanduser().resolve()
    out = Path(args.output)
    out = out if out.is_absolute() else REPO_ROOT / out
    blocking, _alerts = load_policy(REPO_ROOT / "etl" / "config.ini")

    det = cv2.FaceDetectorYN.create(str(Path(args.models_dir) / "face_detection_yunet_2023mar.onnx"),
                                    "", (320, 320), 0.6, 0.3, 50)
    people = load_sources(source, det)
    if len(people) < 2:
        print("Need photos of at least 2 different people.")
        return 2
    names = sorted(people)

    # ---- single images: spread evenly over people, then photos -------------------------
    n_single = max(len(VARIANTS), args.total - 2 * args.pairs)
    per_variant = max(1, n_single // len(VARIANTS))
    rows, count = [], 0
    person_cycle = names.copy()
    random.shuffle(person_cycle)
    pi = 0
    for vname, check, level in VARIANTS:
        for i in range(per_variant):
            person = person_cycle[pi % len(person_cycle)]
            pi += 1
            src_path, img, face = random.choice(people[person])
            other_person = random.choice([n for n in names if n != person])
            other = random.choice(people[other_person])[1]
            data, ext = make_variant(vname, img, face, rng, (img, other))
            rel = Path(vname) / f"{vname}_{i:04d}_{re.sub(r'[^A-Za-z0-9_-]', '_', person)[:40]}{ext}"
            save(out / "single" / rel, data, ext)
            rows.append({"file": rel.as_posix(), "variant": vname, "level": level, "target_check": check or "",
                         "expected_status": expected_status(check, level, blocking), "person": person,
                         "source_file": src_path.name})
            count += 1
    with open(out / "single" / "manifest.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)

    # ---- pairs ---------------------------------------------------------------------------
    multi = [n for n in names if len(people[n]) >= 2]
    if not multi:
        print("No person has 2+ photos - same-person pairs will reuse one photo (mirrored), which is much "
              "easier than a real match. Add more photos per person for realistic match tests.")
    pair_rows = []
    kinds = [k for k, share in PAIR_MIX.items() for _ in range(round(share * args.pairs))]
    for i, kind in enumerate(kinds):
        pid = f"pair_{i:04d}_{kind}"
        if kind.startswith("same_person") or kind == "invalid_candidate":
            pool = multi or names
            person = random.choice(pool)
            photos = people[person]
            a, b = random.sample(photos, 2) if len(photos) >= 2 else (photos[0], photos[0])
            ref = a[1]
            cand = b[1] if b is not a else cv2.flip(b[1], 1)
            expected, cand_person = "PASSED", person
            if kind == "same_person_degraded":
                cand = make_variant(random.choice(["blur_mild", "dark_mild", "bright_mild", "rotate_mild",
                                                   "noise_mild", "lowres_ok"]), cand, b[2], rng, (cand, cand))[0]
            if kind == "invalid_candidate":
                cand = make_variant(random.choice(["blur_strong", "dark_strong", "tiny_face", "no_face",
                                                   "lowres_small"]), cand, b[2], rng, (cand, cand))[0]
                expected = "INVALID"
        else:
            p1, p2 = random.sample(names, 2)
            ref, cand = random.choice(people[p1])[1], random.choice(people[p2])[1]
            person, cand_person, expected = p1, p2, "FAILED"
        save(out / "pairs" / pid / "reference.jpg", ref, ".jpg")
        save(out / "pairs" / pid / "candidate.jpg", cand, ".jpg")
        pair_rows.append({"pair_id": pid, "kind": kind, "expected_status": expected,
                          "reference_person": person, "candidate_person": cand_person})
    if pair_rows:
        with open(out / "pairs" / "pairs.csv", "w", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=list(pair_rows[0]))
            wr.writeheader()
            wr.writerows(pair_rows)

    print(f"Created {count} single images ({len(VARIANTS)} variants x {per_variant}) and "
          f"{len(pair_rows)} pairs ({2 * len(pair_rows)} images) in {out}")
    print(f"Next: python3 scripts/batch_face_detection.py --images {out / 'single'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
