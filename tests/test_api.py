"""The HTTP API (api/main.py) and its storage (api/storage.py).

No OCR or model runs: the pipeline hook is replaced with a fake that returns a
canned extraction, and background work runs inline.
"""

import io
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from api import main, storage
from api.schemas import DOCUMENT_MODELS, DocumentType, KYCExtraction, field_names

NONE = {"value": None, "confidence": "none"}


def extraction(document_type: DocumentType, full_name: str) -> KYCExtraction:
    model = DOCUMENT_MODELS[document_type]
    fields = {name: NONE for name in field_names(model)}
    fields["full_name"] = {
        "value": full_name,
        "raw_text": full_name,
        "confidence": "high",
    }
    return KYCExtraction.model_validate(
        {
            "declared_type": document_type,
            "country": "Fictionland",
            "document": {"document_type": document_type, **fields},
        }
    )


def jpeg(size: tuple[int, int] = (40, 20), **save_args: object) -> bytes:
    out = io.BytesIO()
    Image.new("RGB", size, "white").save(out, "JPEG", **save_args)
    return out.getvalue()


@pytest.fixture
def uploads(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("UPLOAD_DIR", str(tmp_path))
    return tmp_path


@pytest.fixture
def names(monkeypatch: pytest.MonkeyPatch) -> dict[str, str]:
    """Run the pipeline inline; the extracted name is names[document_type]."""
    by_type: dict[str, str] = {}

    def fake_pipeline(image: Path, document_type: DocumentType, country: str):
        assert image.is_file()
        return extraction(document_type, by_type.get(document_type, "ALEX EXAMPLE"))

    monkeypatch.setattr(main, "pipeline", fake_pipeline)
    monkeypatch.setattr(main, "schedule", lambda fn, *args: fn(*args))
    return by_type


@pytest.fixture
def client(uploads: Path, names: dict[str, str]) -> TestClient:
    return TestClient(main.app)


def new_application(client: TestClient) -> str:
    response = client.post("/applications", json={"country": "Fictionland"})
    assert response.status_code == 201
    return response.json()["id"]


def upload(client: TestClient, app_id: str, data: bytes, doc_type: str = "passport"):
    return client.post(
        f"/applications/{app_id}/documents",
        data={"document_type": doc_type},
        files={"file": ("photo.jpg", data, "image/jpeg")},
    )


def test_create_upload_and_read_back(client: TestClient) -> None:
    app_id = new_application(client)

    response = upload(client, app_id, jpeg())
    assert response.status_code == 202
    doc = response.json()
    assert doc["status"] == "processing"

    body = client.get(f"/applications/{app_id}").json()
    assert body["country"] == "Fictionland"
    [stored] = body["documents"]
    assert stored["id"] == doc["id"]
    assert stored["status"] == "done"
    assert stored["extraction"]["document"]["full_name"]["value"] == "ALEX EXAMPLE"
    assert body["packet_flags"] == []


def test_pipeline_failure_marks_the_document_failed(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*_: object) -> KYCExtraction:
        raise RuntimeError("secret internal detail")

    monkeypatch.setattr(main, "pipeline", broken)
    app_id = new_application(client)
    upload(client, app_id, jpeg())

    [doc] = client.get(f"/applications/{app_id}").json()["documents"]
    assert doc["status"] == "failed"
    assert doc["extraction"] is None
    assert "secret" not in doc["error"]


def test_upload_is_stored_without_exif_and_upright(
    client: TestClient, uploads: Path
) -> None:
    exif = Image.Exif()
    exif[0x0112] = 6  # Orientation: rotate 90° clockwise to display
    exif[0x010F] = "ExampleCam"  # Make
    exif[0x8825] = {1: "N", 2: (51.0, 30.0, 0.0)}  # GPS IFD
    original = jpeg((40, 20), exif=exif.tobytes())
    assert Image.open(io.BytesIO(original)).getexif()

    app_id = new_application(client)
    doc_id = upload(client, app_id, original).json()["id"]

    stored = storage.image_path(app_id, doc_id)
    assert stored.is_relative_to(uploads)
    with Image.open(stored) as img:
        assert img.format == "JPEG"
        assert not img.getexif()
        assert "exif" not in img.info
        assert img.size == (20, 40)  # the rotation was applied
    assert b"ExampleCam" not in stored.read_bytes()


def test_other_image_formats_are_converted(client: TestClient) -> None:
    out = io.BytesIO()
    Image.new("RGBA", (10, 10)).save(out, "PNG")
    app_id = new_application(client)
    doc_id = upload(client, app_id, out.getvalue()).json()["id"]
    with Image.open(storage.image_path(app_id, doc_id)) as img:
        assert (img.format, img.mode) == ("JPEG", "RGB")


def test_non_image_is_rejected(client: TestClient, uploads: Path) -> None:
    app_id = new_application(client)
    response = upload(client, app_id, b"%PDF-1.7 not an image")
    assert response.status_code == 415
    assert list((uploads / app_id).glob("*.jpg")) == []


def test_oversize_upload_is_rejected(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(main, "MAX_UPLOAD_BYTES", 100)
    app_id = new_application(client)
    assert upload(client, app_id, jpeg((200, 200))).status_code == 413


def test_unknown_document_type_is_rejected(client: TestClient) -> None:
    app_id = new_application(client)
    assert upload(client, app_id, jpeg(), doc_type="library_card").status_code == 422


@pytest.mark.parametrize(
    ("app_id", "status"),
    [("0" * 32, 404), ("not-an-id", 422), ("A" * 32, 422)],
)
def test_bad_application_ids(client: TestClient, app_id: str, status: int) -> None:
    assert client.get(f"/applications/{app_id}").status_code == status
    assert upload(client, app_id, jpeg()).status_code == status


def test_blank_country_is_rejected(client: TestClient) -> None:
    assert client.post("/applications", json={"country": ""}).status_code == 422


def test_packet_flags_name_both_documents(
    client: TestClient, names: dict[str, str]
) -> None:
    names["passport"] = "ALEX JORDAN EXAMPLE"
    names["utility_bill"] = "MORGAN SAMPLE"
    app_id = new_application(client)
    first = upload(client, app_id, jpeg(), "passport").json()["id"]
    second = upload(client, app_id, jpeg(), "utility_bill").json()["id"]

    [flag] = client.get(f"/applications/{app_id}").json()["packet_flags"]
    assert flag["code"] == "NAME_MISMATCH"
    assert flag["document_ids"] == [first, second]


def test_purge_removes_only_expired_applications(uploads: Path) -> None:
    now = datetime(2026, 12, 2, tzinfo=UTC)
    old = storage.create_application("Fictionland", now=now - timedelta(days=8))
    recent = storage.create_application("Fictionland", now=now - timedelta(days=6))
    (uploads / "notes").mkdir()  # not an application folder: left alone

    assert storage.purge_expired(now) == [old.id]
    assert not (uploads / old.id).exists()
    assert (uploads / recent.id).exists()
    assert (uploads / "notes").exists()


def test_purge_removes_an_unreadable_application_by_age(uploads: Path) -> None:
    folder = uploads / storage.new_id()
    folder.mkdir()
    (folder / "application.json").write_text("{broken")
    later = datetime.now(UTC) + storage.RETENTION + timedelta(hours=1)
    assert storage.purge_expired(later) == [folder.name]


def test_update_after_purge_does_nothing(uploads: Path) -> None:
    app = storage.create_application("Fictionland")
    doc = storage.add_document(app.id, "passport", jpeg())
    assert doc is not None
    storage.purge_expired(datetime.now(UTC) + timedelta(days=8))
    storage.update_document(app.id, doc.id, status="done")  # no error
    assert not (uploads / app.id).exists()


def test_root_redirects_to_capture_app(client: TestClient) -> None:
    response = client.get("/", follow_redirects=False)
    assert response.headers["location"] == "/capture/"
    page = client.get("/capture/")
    assert page.status_code == 200
    assert "<html" in page.text.lower()
