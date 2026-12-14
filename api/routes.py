"""HTTP endpoints - thin: read the upload(s), call the service, return its response.

Sync handlers on purpose: FastAPI runs them in its thread pool, keeping CPU-bound
model work off the event loop."""

from __future__ import annotations

import os

from fastapi import APIRouter, Depends, File, UploadFile
from fastapi.responses import FileResponse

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
