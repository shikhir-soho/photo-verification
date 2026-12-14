"""member-photo-verification - FastAPI application (processes API requests).

Deployed by server.py:  python3 server.py   (port 3000, like other house services)
Docs: http://127.0.0.1:3000/docs
"""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager

os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

from fastapi import FastAPI  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402

from api.routes import router  # noqa: E402
from api.config import get_settings  # noqa: E402
from api.ml.registry import ModelRegistry  # noqa: E402
from api.services.validation import ValidationService  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Models load once at start-up and are shared by every request.
    if not hasattr(app.state, "validation_service"):          # tests may inject their own
        settings = get_settings()
        app.state.validation_service = ValidationService(ModelRegistry(settings), settings)
    yield


def create_app() -> FastAPI:
    app = FastAPI(title="member-photo-verification", version="1.0.0", lifespan=lifespan,
                  description="Offline profile-photo validation and face similarity. "
                              "Images are processed in memory and never stored.")
    app.include_router(router)

    # Lets browser pages (e.g. web/profile_photo_verification.html) call the API.
    settings = get_settings()
    app.add_middleware(CORSMiddleware, allow_origin_regex=settings.cors_origin_regex,
                       allow_methods=["GET", "POST"], allow_headers=["*"])

    @app.middleware("http")
    async def no_store(request, call_next):
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"     # results relate to personal photos
        return response

    return app


app = create_app()
