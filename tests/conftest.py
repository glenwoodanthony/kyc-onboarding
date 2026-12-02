"""Fixtures for the API tests: a temporary upload root and an inline fake pipeline."""

from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from api import main
from api.schemas import DocumentType, KYCExtraction
from tests.api_support import extraction


class FakeResults(dict[str, str]):
    """Extracted full_name by document type, plus `flags` by document type."""

    def __init__(self) -> None:
        super().__init__()
        self.flags: dict[str, list[dict[str, Any]]] = {}


@pytest.fixture
def uploads(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "uploads"
    root.mkdir()
    monkeypatch.setenv("UPLOAD_DIR", str(root))
    return root


@pytest.fixture
def names(monkeypatch: pytest.MonkeyPatch) -> FakeResults:
    """Run the pipeline inline, returning a canned extraction per document type."""
    results = FakeResults()

    def fake_pipeline(
        image: Path, document_type: DocumentType, country: str
    ) -> KYCExtraction:
        assert image.is_file()
        return extraction(
            document_type,
            results.get(document_type, "ALEX EXAMPLE"),
            results.flags.get(document_type),
        )

    monkeypatch.setattr(main, "pipeline", fake_pipeline)
    monkeypatch.setattr(main, "schedule", lambda fn, *args: fn(*args))
    return results


@pytest.fixture
def client(uploads: Path, names: FakeResults) -> TestClient:
    return TestClient(main.app)
