"""Request-level helpers shared by every route."""

from __future__ import annotations

from fastapi import HTTPException, Request, UploadFile, status

from api.config import Settings, get_settings
from api.services.validation import ValidationService


def get_service(request: Request) -> ValidationService:
    return request.app.state.validation_service


def read_upload(file: UploadFile, settings: Settings | None = None) -> bytes:
    """Read an upload into memory (never to disk), enforcing the size limit."""
    settings = settings or get_settings()
    data = file.file.read(settings.max_upload_bytes + 1)
    if len(data) > settings.max_upload_bytes:
        raise HTTPException(status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                            f"{file.filename or 'File'} is larger than {settings.max_upload_mb} MB.")
    if not data:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, f"{file.filename or 'File'} is empty.")
    return data
