"""Helpers shared by the API tests (test_api.py, test_reviewer.py)."""

import io
from typing import Any

from fastapi.testclient import TestClient
from PIL import Image

from api.schemas import DOCUMENT_MODELS, DocumentType, KYCExtraction, field_names

NONE = {"value": None, "confidence": "none"}


def extraction(
    document_type: DocumentType,
    full_name: str,
    flags: list[dict[str, Any]] | None = None,
) -> KYCExtraction:
    """A canned extraction: only full_name filled, plus any flags given."""
    model = DOCUMENT_MODELS[document_type]
    fields: dict[str, Any] = {name: NONE for name in field_names(model)}
    fields["full_name"] = {
        "value": full_name,
        "raw_text": full_name,
        "confidence": "high",
    }
    return KYCExtraction.model_validate(
        {
            "declared_type": document_type,
            "country": "Fictionland",
            "document": {
                "document_type": document_type,
                **fields,
                "flags": flags or [],
            },
        }
    )


def jpeg(size: tuple[int, int] = (40, 20), **save_args: Any) -> bytes:
    out = io.BytesIO()
    Image.new("RGB", size, "white").save(out, "JPEG", **save_args)
    return out.getvalue()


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
