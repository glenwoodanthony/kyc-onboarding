"""The Docker setup: the health route, and what the build context may contain."""

from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent


def test_health(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_dockerignore_is_an_allowlist_without_personal_data() -> None:
    lines = [
        line.strip()
        for line in (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    ]
    assert lines[0] == "*"
    included = [line[1:] for line in lines if line.startswith("!")]
    for private in ("uploads", "secrets", ".env", "synthetic", ".venv", ".claude"):
        assert not any(path.lstrip("/").startswith(private) for path in included), (
            private
        )


def test_compose_passes_named_variables_not_the_whole_env_file() -> None:
    compose = (ROOT / "compose.yaml").read_text(encoding="utf-8")
    assert "env_file" not in compose
