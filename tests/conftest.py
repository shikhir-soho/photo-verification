"""Test fixtures.

Unit tests use synthetic images (no real people) and the real core models with call
counters, to prove the gating rules. Integration tests use your own photos placed in
tests/images/ (reference.jpg + candidate.jpg of the same consenting person) and are
skipped when those files are absent - never commit real member/employee photos.
"""

from __future__ import annotations

import io
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from api.config import get_settings
from api.main import create_app
from api.ml.registry import ModelRegistry
from api.services.validation import ValidationService

IMAGES = Path(__file__).parent / "images"


class CallCounter:
    """Wraps a model and counts calls to `detect` / `embed`."""

    def __init__(self, model):
        self._model, self.info, self.calls = model, model.info, 0
        self.threshold = getattr(model, "threshold", None)

    def detect(self, *a, **k):
        self.calls += 1
        return self._model.detect(*a, **k)

    def embed(self, *a, **k):
        self.calls += 1
        return self._model.embed(*a, **k)


def core_settings():
    # Core models only (fast start-up); honours CONFIG_PATH / MODELS_DIR.
    return get_settings().model_copy(update={"comparison_models": False}, deep=True)


@pytest.fixture(scope="session")
def registry():
    return ModelRegistry(core_settings())


@pytest.fixture()
def spied(registry):
    """Registry whose detector and recogniser count their calls."""
    det, rec = CallCounter(registry.primary_detector), CallCounter(registry.decision)
    orig = (registry.primary_detector, registry.detectors, registry.recognisers, registry.decision)
    registry.primary_detector, registry.detectors = det, [det]
    registry.recognisers, registry.decision = [rec], rec
    yield registry, det, rec
    registry.primary_detector, registry.detectors, registry.recognisers, registry.decision = orig


@pytest.fixture()
def client(spied):
    registry = spied[0]
    app = create_app()
    app.state.validation_service = ValidationService(registry, core_settings())
    with TestClient(app) as c:
        yield c


# ---- synthetic images (no faces, no real people) -----------------------------
def encode(img: np.ndarray, fmt: str = "JPEG") -> bytes:
    buf = io.BytesIO()
    Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).save(buf, fmt, quality=95)
    return buf.getvalue()


@pytest.fixture()
def scene_800() -> bytes:
    """Colourful, sharp 800x800 scene with no face: passes image checks, fails face checks."""
    img = np.zeros((800, 800, 3), np.uint8)
    img[:] = np.linspace(60, 200, 800, dtype=np.uint8)[None, :, None]
    for i in range(12):
        cv2.circle(img, (60 + i * 60, 400), 25, ((i * 40) % 255, 120, 255 - i * 20), -1)
        cv2.rectangle(img, (i * 65, 100), (i * 65 + 40, 160), (30, 200 - i * 10, 90), -1)
    return encode(img)


@pytest.fixture()
def tiny_300() -> bytes:
    return encode(np.full((300, 300, 3), 128, np.uint8))


def own_photo(name: str) -> bytes:
    path = IMAGES / name
    if not path.is_file():
        pytest.skip(f"put a consented test photo at tests/images/{name} to run this test")
    return path.read_bytes()
