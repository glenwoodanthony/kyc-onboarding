"""Files-only storage for applications and their uploaded documents.

Layout, under the upload root (`uploads/` in the repo, git-ignored; `UPLOAD_DIR`
overrides it, which tests use):

    <app_id>/application.json   the Application record below
    <app_id>/<doc_id>.jpg       the cleaned image (EXIF and other metadata removed)

Ids are 32 lowercase hex characters (uuid4().hex) and are checked before any path
is built, so an id can't reach outside the root. Every write replaces the JSON file
atomically, under one process-wide lock: the pipeline thread and request handlers
both update records.

`purge_expired` deletes whole applications once they're older than RETENTION. The
API runs it at startup and then hourly.
"""

import io
import os
import re
import shutil
import threading
import warnings
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from PIL import Image, ImageOps
from pydantic import BaseModel, ConfigDict

from api.schemas import DocumentType

ROOT = Path(__file__).resolve().parent.parent

# Uploads may be real identity documents, so they're kept no longer than this.
RETENTION = timedelta(days=7)

ID_PATTERN = r"^[0-9a-f]{32}$"
_ID_RE = re.compile(ID_PATTERN)

JPEG_QUALITY = 92

DocumentStatus = Literal["processing", "done", "failed"]
Outcome = Literal["approve", "reject", "request_document"]

_lock = threading.Lock()


class InvalidImage(ValueError):
    """The upload isn't an image Pillow can read, or is too large to decode safely."""


class DocumentRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    document_type: DocumentType
    status: DocumentStatus
    uploaded_at: datetime
    # Short, safe to show the applicant; details go to the server log.
    error: str | None = None
    # KYCExtraction.model_dump(mode="json"); kept as plain JSON so loading a stored
    # record never re-runs the extraction validators.
    extraction: dict[str, Any] | None = None


class Decision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    outcome: Outcome
    reason: str
    reviewer: str
    decided_at: datetime


class Application(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    country: str
    created_at: datetime
    documents: list[DocumentRecord] = []
    # Reviewer decisions, oldest first; the last is the current one. Deleted with
    # the application, like everything else here.
    decisions: list[Decision] = []

    @property
    def expires_at(self) -> datetime:
        return self.created_at + RETENTION


def upload_root() -> Path:
    return Path(os.environ.get("UPLOAD_DIR") or ROOT / "uploads")


def new_id() -> str:
    return uuid4().hex


def is_valid_id(value: str) -> bool:
    return bool(_ID_RE.fullmatch(value))


def _app_dir(app_id: str) -> Path:
    if not is_valid_id(app_id):
        raise ValueError(f"invalid id: {app_id!r}")
    return upload_root() / app_id


def image_path(app_id: str, doc_id: str) -> Path:
    if not is_valid_id(doc_id):
        raise ValueError(f"invalid id: {doc_id!r}")
    return _app_dir(app_id) / f"{doc_id}.jpg"


def _write_atomic(path: Path, data: bytes) -> None:
    tmp = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def _save(app: Application) -> None:
    path = _app_dir(app.id) / "application.json"
    _write_atomic(path, app.model_dump_json(indent=2).encode("utf-8"))


def _load(app_id: str) -> Application | None:
    try:
        path = _app_dir(app_id) / "application.json"
        return Application.model_validate_json(path.read_bytes())
    except (ValueError, FileNotFoundError):
        return None


def create_application(country: str, *, now: datetime | None = None) -> Application:
    app = Application(id=new_id(), country=country, created_at=now or datetime.now(UTC))
    with _lock:
        _app_dir(app.id).mkdir(parents=True)
        _save(app)
    return app


def load_application(app_id: str) -> Application | None:
    with _lock:
        return _load(app_id)


def list_applications() -> list[Application]:
    """Every readable application, in no particular order."""
    with _lock:
        loaded = (_load(folder.name) for folder in _applications())
        return [app for app in loaded if app is not None]


def add_decision(app_id: str, decision: Decision) -> Application | None:
    """Append a reviewer decision. None if there's no such application."""
    with _lock:
        app = _load(app_id)
        if app is None:
            return None
        app.decisions.append(decision)
        _save(app)
        return app


def add_document(
    app_id: str, document_type: DocumentType, image: bytes
) -> DocumentRecord | None:
    """Store a cleaned image and a `processing` record. None if there's no such application."""
    with _lock:
        app = _load(app_id)
        if app is None:
            return None
        doc = DocumentRecord(
            id=new_id(),
            document_type=document_type,
            status="processing",
            uploaded_at=datetime.now(UTC),
        )
        _write_atomic(image_path(app_id, doc.id), image)
        app.documents.append(doc)
        _save(app)
        return doc


def update_document(app_id: str, doc_id: str, **changes: Any) -> None:
    """Change one document's record. Does nothing if it was purged meanwhile."""
    with _lock:
        app = _load(app_id)
        if app is None:
            return
        for i, doc in enumerate(app.documents):
            if doc.id == doc_id:
                app.documents[i] = DocumentRecord.model_validate(
                    doc.model_dump() | changes
                )
                _save(app)
                return


def _applications() -> Iterator[Path]:
    root = upload_root()
    if root.is_dir():
        yield from (p for p in root.iterdir() if p.is_dir() and is_valid_id(p.name))


def purge_expired(now: datetime | None = None) -> list[str]:
    """Delete applications created more than RETENTION ago; return their ids.

    A folder with no readable record falls back to its modification time, so a
    half-written or corrupt application is still removed in time.
    """
    now = now or datetime.now(UTC)
    removed: list[str] = []
    with _lock:
        for folder in _applications():
            app = _load(folder.name)
            created = (
                app.created_at
                if app is not None
                else datetime.fromtimestamp(folder.stat().st_mtime, UTC)
            )
            if now - created > RETENTION:
                shutil.rmtree(folder, ignore_errors=True)
                removed.append(folder.name)
    return removed


def clean_image(data: bytes) -> bytes:
    """Re-encode an upload as a JPEG with no metadata, rotated upright.

    The pixels are copied into a fresh image, so nothing from the original file
    (EXIF with GPS and device details, XMP, ICC, comments) can carry over. The EXIF
    orientation is applied first so the stored image is the right way up.
    """
    try:
        with warnings.catch_warnings():
            # Pillow only warns between 1x and 2x its pixel limit; refuse those too.
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data)) as img:
                upright = ImageOps.exif_transpose(img).convert("RGB")
    except (
        OSError,  # includes UnidentifiedImageError: not an image
        SyntaxError,
        ValueError,
        Image.DecompressionBombError,
        Image.DecompressionBombWarning,
    ) as exc:
        raise InvalidImage(str(exc)) from exc

    clean = Image.frombytes("RGB", upright.size, upright.tobytes())
    out = io.BytesIO()
    clean.save(out, "JPEG", quality=JPEG_QUALITY)
    return out.getvalue()
