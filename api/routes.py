"""HTTP endpoints - thin: read the upload(s), call the service, return its response.

Sync handlers on purpose: FastAPI runs them in its thread pool, keeping CPU-bound
model work off the event loop."""

from __future__ import annotations

import os

import io
import ipaddress
import socket
import urllib.error
import urllib.request
from urllib.parse import urlparse

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile, status
from fastapi.responses import FileResponse, Response

from api.dependencies import get_service, read_upload
from api.overrides import apply_overrides, threshold_overrides
from api.ml.catalogue import CATALOGUE
from api.schemas import FaceDetectionResponse, FaceSimilarityResponse, HealthResponse, LicenceInfo
from api.services.validation import ValidationService

router = APIRouter()


WEB_PAGE = os.path.join(os.path.dirname(os.path.dirname(__file__)), "web", "profile_photo_verification.html")


@router.get("/", tags=["ops"], include_in_schema=False)
def root():
    """Serve the demo page if it is present, else a small JSON identage."""
    if os.path.isfile(WEB_PAGE):
        return FileResponse(WEB_PAGE)
    return {"service": "member-photo-verification"}


@router.get("/ui", tags=["ops"], include_in_schema=False)
def ui():
    return FileResponse(WEB_PAGE)


_IMAGE_MEDIA = {"JPEG": "image/jpeg", "PNG": "image/png", "WEBP": "image/webp", "BMP": "image/bmp"}


@router.get("/fetch_image", tags=["ops"],
            summary="Download an image from a URL (used by the web page's paste-a-URL feature)",
            description="Fetches the URL server-side and returns the image bytes so the page can put it in the "
                        "form. The validation endpoints still accept an uploaded image only. 400 'URL has no "
                        "image.' if the URL can't be fetched or isn't an image.")
def fetch_image(url: str = Query(..., description="http(s) URL of an image"),
                service: ValidationService = Depends(get_service)):
    def no_image():
        return HTTPException(status.HTTP_400_BAD_REQUEST, "URL has no image.")

    parsed = urlparse(url.strip())
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise no_image()
    # SSRF guard: refuse private / loopback / link-local / reserved hosts
    try:
        ip = ipaddress.ip_address(socket.gethostbyname(parsed.hostname))
    except (socket.gaierror, ValueError):
        raise no_image()
    if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
        raise no_image()

    limit = service.settings.max_upload_bytes
    req = urllib.request.Request(url, headers={"User-Agent": "photo-verification-demo"})
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:          # noqa: S310 (scheme checked above)
            data = resp.read(limit + 1)
    except (urllib.error.URLError, OSError, ValueError):
        raise no_image()
    if not data:
        raise no_image()
    if len(data) > limit:
        raise HTTPException(status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                            f"Image is larger than {service.settings.max_upload_mb} MB.")
    try:
        from PIL import Image
        with Image.open(io.BytesIO(data)) as im:
            fmt = (im.format or "").upper()
    except Exception:
        raise no_image()
    if fmt not in service.settings.allowed_formats:
        raise no_image()
    name = os.path.basename(parsed.path) or "image"
    return Response(content=data, media_type=_IMAGE_MEDIA.get(fmt, "application/octet-stream"),
                    headers={"Content-Disposition": f'inline; filename="{name}"'})


@router.get("/ping", tags=["ops"], summary="Liveness / readiness probe")
def ping():
    return {"status": "ok"}


@router.post("/face_detection", response_model=FaceDetectionResponse, tags=["validation"],
             summary="Validate one image: image checks, then face detection + face checks",
             description="Optional form fields override the config.ini thresholds for this request only.")
def face_detection(image: UploadFile = File(..., description="Photo to validate"),
                   overrides: dict = Depends(threshold_overrides),
                   service: ValidationService = Depends(get_service)):
    settings = apply_overrides(service.settings, overrides)
    response = service.face_detection(read_upload(image, service.settings), settings)
    response.config_overrides = overrides
    return response


@router.post("/face_similarity", response_model=FaceSimilarityResponse, tags=["validation"],
             summary="Validate two images, then compare faces only if both are fully valid",
             description="Optional form fields override the config.ini thresholds for this request only "
                         "(applied to both images).")
def face_similarity(reference_image: UploadFile = File(..., description="Trusted photo on file"),
                    candidate_image: UploadFile = File(..., description="New photo to verify"),
                    overrides: dict = Depends(threshold_overrides),
                    service: ValidationService = Depends(get_service)):
    settings = apply_overrides(service.settings, overrides)
    response = service.face_similarity(read_upload(reference_image, service.settings),
                                       read_upload(candidate_image, service.settings), settings)
    response.config_overrides = overrides
    return response


@router.get("/health", response_model=HealthResponse, tags=["ops"])
def health(service: ValidationService = Depends(get_service)):
    registry = service.registry
    return HealthResponse(status="ok", app_env=service.settings.app_env, decision_model=registry.decision.info.key,
                          models_loaded=registry.loaded_keys, models_unavailable=registry.unavailable)


@router.get("/licences", response_model=list[LicenceInfo], tags=["ops"],
            summary="Licence details for every model the service uses")
def licences(service: ValidationService = Depends(get_service)):
    loaded = set(service.registry.loaded_keys)
    return [LicenceInfo.from_info(info, info.key in loaded) for info in CATALOGUE.values()]
