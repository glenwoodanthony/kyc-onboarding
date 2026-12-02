"""HTTP API for the capture app: create an application, upload documents, read results.

    uv run uvicorn api.main:app --host 0.0.0.0 --port 8000

- POST /applications                    {"country": ...} -> 201, the new application
- POST /applications/{id}/documents     multipart document_type + file -> 202
- GET  /applications/{id}               the application, each document's status and
                                        extraction, and cross-document packet flags
- /capture/                             the capture PWA (capture/), same origin

Each upload is cleaned (api.storage.clean_image: EXIF and other metadata removed)
before anything is written, then OCR and extraction run on one background worker.
PP-OCR on CPU plus the local model take about 75 s a document, so the client polls
GET /applications/{id}. Applications are deleted RETENTION (7 days) after creation.
"""

import asyncio
import contextlib
import logging
from collections.abc import AsyncIterator, Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Annotated, Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi import Path as PathParam
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from starlette.formparsers import MultiPartParser

from api import storage
from api.schemas import DocumentType, FlagCode, KYCExtraction, KYCPacket

logger = logging.getLogger(__name__)

CAPTURE_DIR = storage.ROOT / "capture"

MAX_UPLOAD_BYTES = 15 * 1024 * 1024
# How often the retention sweep runs while the server is up.
PURGE_INTERVAL_SECONDS = 60 * 60

# Starlette spools each uploaded file to a temp file on disk once it passes 1 MB.
# Keep uploads up to our limit in memory instead, so an original photo with its EXIF
# never touches the disk; only the cleaned image is written.
MultiPartParser.spool_max_size = MAX_UPLOAD_BYTES + 1

AppId = Annotated[str, PathParam(pattern=storage.ID_PATTERN)]


# --- pipeline --------------------------------------------------------------


def run_pipeline(
    image: Path, document_type: DocumentType, country: str
) -> KYCExtraction:
    """OCR then extract one image. PP-OCR on CPU leaves the GPU to Ollama."""
    from api.extract import extract
    from api.ocr import ocr_image

    return extract(ocr_image(image, use_gpu=False), document_type, country)


# Module-level hooks, so tests can run the pipeline inline with a fake.
pipeline: Callable[[Path, DocumentType, str], KYCExtraction] = run_pipeline

# One worker: Paddle isn't thread-safe, and OCR and Ollama compete for the machine.
_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="pipeline")


def schedule(fn: Callable[..., None], *args: Any) -> None:
    _executor.submit(fn, *args)


def process_document(
    app_id: str, doc_id: str, document_type: DocumentType, country: str
) -> None:
    try:
        result = pipeline(storage.image_path(app_id, doc_id), document_type, country)
    except Exception:
        # The applicant sees a short message; the details stay in the server log.
        logger.exception("pipeline failed for document %s", doc_id)
        storage.update_document(
            app_id, doc_id, status="failed", error="We couldn't process this photo."
        )
        return
    storage.update_document(
        app_id, doc_id, status="done", extraction=result.model_dump(mode="json")
    )


# --- app -------------------------------------------------------------------


async def _purge_forever() -> None:
    while True:
        try:
            removed = await asyncio.to_thread(storage.purge_expired)
            if removed:
                logger.info("deleted %d expired application(s)", len(removed))
        except Exception:
            logger.exception("retention sweep failed")
        await asyncio.sleep(PURGE_INTERVAL_SECONDS)


@contextlib.asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    task = asyncio.create_task(_purge_forever())
    try:
        yield
    finally:
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task


app = FastAPI(title="KYC onboarding", lifespan=lifespan)


class NewApplication(BaseModel):
    model_config = ConfigDict(extra="forbid")

    country: Annotated[str, Field(min_length=1, max_length=100)]


class PacketFlag(BaseModel):
    code: FlagCode
    message: str
    document_ids: list[str]


class ApplicationView(storage.Application):
    # Cross-document checks (name and date-of-birth mismatches) over the documents
    # that have been extracted so far.
    packet_flags: list[PacketFlag] = Field(default_factory=list)


def _packet_flags(application: storage.Application) -> list[PacketFlag]:
    done = [d for d in application.documents if d.status == "done" and d.extraction]
    if len(done) < 2:
        return []
    try:
        packet = KYCPacket.model_validate(
            {"documents": [d.extraction["document"] for d in done if d.extraction]}
        )
    except ValidationError:
        logger.exception("couldn't build a packet for application %s", application.id)
        return []
    return [
        PacketFlag(
            code=f.code,
            message=f.message,
            document_ids=[done[i].id for i in f.documents],
        )
        for f in packet.flags
    ]


def _get_or_404(app_id: str) -> storage.Application:
    application = storage.load_application(app_id)
    if application is None:
        raise HTTPException(404, "application not found")
    return application


@app.post("/applications", status_code=201)
def create_application(body: NewApplication) -> storage.Application:
    return storage.create_application(body.country.strip())


@app.get("/applications/{app_id}")
def get_application(app_id: AppId) -> ApplicationView:
    application = _get_or_404(app_id)
    return ApplicationView(
        **application.model_dump(), packet_flags=_packet_flags(application)
    )


@app.post("/applications/{app_id}/documents", status_code=202)
async def upload_document(
    app_id: AppId,
    document_type: Annotated[DocumentType, Form()],
    file: Annotated[UploadFile, File()],
) -> storage.DocumentRecord:
    application = _get_or_404(app_id)
    data = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, f"image is over {MAX_UPLOAD_BYTES // 2**20} MB")
    try:
        image = await asyncio.to_thread(storage.clean_image, data)
    except storage.InvalidImage:
        raise HTTPException(415, "the upload isn't a readable image") from None
    del data

    doc = storage.add_document(app_id, document_type, image)
    if doc is None:  # purged between the check and the write
        raise HTTPException(404, "application not found")
    schedule(process_document, app_id, doc.id, document_type, application.country)
    return doc


@app.get("/", include_in_schema=False)
def root() -> RedirectResponse:
    return RedirectResponse("/capture/")


app.mount("/capture", StaticFiles(directory=CAPTURE_DIR, html=True), name="capture")
