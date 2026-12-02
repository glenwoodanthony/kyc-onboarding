"""The staff API (api/reviewer.py) and reviewer sign-in (api/auth.py)."""

import json
import time
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api import auth, main, storage
from tests.api_support import jpeg, new_application, upload
from tests.conftest import FakeResults

SECRET = "s" * 40
USER = "rev.one"
PASSWORD = "correct horse battery"


@pytest.fixture(autouse=True)
def _no_lockouts() -> Iterator[None]:
    auth._failures.clear()
    yield
    auth._failures.clear()


@pytest.fixture
def reviewers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "reviewers.json"
    auth.save_reviewers(path, {USER: auth.hash_password(PASSWORD)})
    monkeypatch.setenv("REVIEWERS_FILE", str(path))
    monkeypatch.setenv("SESSION_SECRET", SECRET)
    return path


@pytest.fixture
def staff(client: TestClient, reviewers: Path) -> TestClient:
    """The same client, signed in as USER."""
    response = client.post(
        "/staff/login", json={"username": USER, "password": PASSWORD}
    )
    assert response.status_code == 200
    return client


def anonymous(client: TestClient) -> TestClient:
    client.cookies.clear()
    return client


# --- sign in ---------------------------------------------------------------


def test_login_sets_a_strict_http_only_cookie(
    client: TestClient, reviewers: Path
) -> None:
    response = client.post(
        "/staff/login", json={"username": USER, "password": PASSWORD}
    )
    assert response.json() == {"username": USER}
    cookie = response.headers["set-cookie"].lower()
    assert "httponly" in cookie
    assert "samesite=strict" in cookie
    assert "secure" not in cookie  # plain HTTP here
    assert client.get("/staff/me").json() == {"username": USER}


def test_cookie_is_secure_behind_https(client: TestClient, reviewers: Path) -> None:
    response = client.post(
        "/staff/login",
        json={"username": USER, "password": PASSWORD},
        headers={"X-Forwarded-Proto": "https"},
    )
    assert "secure" in response.headers["set-cookie"].lower()


@pytest.mark.parametrize(
    ("username", "password"), [(USER, "wrong password!"), ("nobody", PASSWORD)]
)
def test_bad_credentials_are_refused_alike(
    client: TestClient, reviewers: Path, username: str, password: str
) -> None:
    response = client.post(
        "/staff/login", json={"username": username, "password": password}
    )
    assert response.status_code == 401
    assert response.json()["detail"] == "wrong username or password"
    assert "set-cookie" not in response.headers


def test_lockout_after_repeated_failures(client: TestClient, reviewers: Path) -> None:
    for _ in range(auth.MAX_FAILURES):
        bad = {"username": USER, "password": "wrong password!"}
        assert client.post("/staff/login", json=bad).status_code == 401
    good = {"username": USER, "password": PASSWORD}
    assert client.post("/staff/login", json=good).status_code == 429


def test_lockout_expires() -> None:
    start = time.time()
    for _ in range(auth.MAX_FAILURES):
        auth.record_failure("someone", start)
    assert auth.is_locked("someone", start + 1)
    assert not auth.is_locked("someone", start + auth.LOCKOUT_SECONDS + 1)


def test_login_must_be_json(client: TestClient, reviewers: Path) -> None:
    response = client.post(
        "/staff/login", data={"username": USER, "password": PASSWORD}
    )
    assert response.status_code == 415


def test_logout_clears_the_cookie(staff: TestClient) -> None:
    staff.post("/staff/logout", json={})
    assert staff.get("/staff/me").status_code == 401


# --- sessions --------------------------------------------------------------


def test_tampered_cookie_is_refused(client: TestClient, reviewers: Path) -> None:
    token = auth.make_session(USER, SECRET)
    _, signature = token.split(".")
    forged = auth._b64(json.dumps({"u": USER, "exp": 2**40}).encode())
    client.cookies.set(auth.COOKIE_NAME, f"{forged}.{signature}")
    assert client.get("/staff/me").status_code == 401


def test_cookie_signed_with_another_secret_is_refused(
    client: TestClient, reviewers: Path
) -> None:
    client.cookies.set(auth.COOKIE_NAME, auth.make_session(USER, "x" * 40))
    assert client.get("/staff/me").status_code == 401


def test_expired_session_is_refused(client: TestClient, reviewers: Path) -> None:
    old = time.time() - auth.SESSION_SECONDS - 1
    client.cookies.set(auth.COOKIE_NAME, auth.make_session(USER, SECRET, old))
    assert client.get("/staff/me").status_code == 401


def test_removing_a_reviewer_ends_their_session(
    staff: TestClient, reviewers: Path
) -> None:
    auth.save_reviewers(reviewers, {"someone.else": auth.hash_password(PASSWORD)})
    assert staff.get("/staff/me").status_code == 401


def test_passwords_are_salted_and_verified() -> None:
    first, second = auth.hash_password(PASSWORD), auth.hash_password(PASSWORD)
    assert first != second
    assert PASSWORD not in first
    assert auth.verify_password(PASSWORD, first)
    assert not auth.verify_password("nope", first)
    assert not auth.verify_password(PASSWORD, "garbage")


# --- access control --------------------------------------------------------

STAFF_GETS = [
    "/staff/me",
    "/staff/applications",
    f"/staff/applications/{'0' * 32}",
    f"/staff/applications/{'0' * 32}/documents/{'1' * 32}/image",
]


@pytest.mark.parametrize("path", STAFF_GETS)
def test_staff_routes_need_a_session(
    client: TestClient, reviewers: Path, path: str
) -> None:
    assert client.get(path).status_code == 401


def test_decision_needs_a_session(client: TestClient, reviewers: Path) -> None:
    app_id = new_application(client)
    response = client.post(
        f"/staff/applications/{app_id}/decision",
        json={"outcome": "approve", "reason": "looks fine"},
    )
    assert response.status_code == 401


@pytest.mark.parametrize("secret", ["", "too-short"])
def test_staff_routes_are_unavailable_until_set_up(
    client: TestClient,
    reviewers: Path,
    monkeypatch: pytest.MonkeyPatch,
    secret: str,
) -> None:
    monkeypatch.setenv("SESSION_SECRET", secret)
    good = {"username": USER, "password": PASSWORD}
    assert client.post("/staff/login", json=good).status_code == 503
    assert client.get("/staff/applications").status_code == 503
    # The applicant side doesn't need any of this.
    assert client.post("/applications", json={"country": "X"}).status_code == 201


def test_missing_reviewers_file_means_not_set_up(
    client: TestClient, reviewers: Path
) -> None:
    reviewers.unlink()
    assert client.get("/staff/me").status_code == 503


# --- queue and detail ------------------------------------------------------


def test_queue_puts_flagged_undecided_first_and_decided_last(
    staff: TestClient, names: FakeResults
) -> None:
    clean = new_application(staff)
    upload(staff, clean, jpeg(), "passport")

    decided = new_application(staff)
    upload(staff, decided, jpeg(), "passport")
    staff.post(
        f"/staff/applications/{decided}/decision",
        json={"outcome": "approve", "reason": "all good"},
    )

    names.flags["utility_bill"] = [
        {"code": "PROMPT_INJECTION_SUSPECTED", "message": "L9 withheld"}
    ]
    flagged = new_application(staff)
    upload(staff, flagged, jpeg(), "utility_bill")

    queue = staff.get("/staff/applications").json()
    assert [a["id"] for a in queue] == [flagged, clean, decided]
    first = queue[0]
    assert first["attention"] == ["PROMPT_INJECTION_SUSPECTED"]
    assert first["documents"] == {"processing": 0, "done": 1, "failed": 0}
    assert first["document_types"] == ["utility_bill"]
    assert queue[1]["attention"] == []
    assert queue[2]["decision"]["outcome"] == "approve"


def test_failed_documents_need_attention(
    staff: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*_: object) -> None:
        raise RuntimeError("boom")

    monkeypatch.setattr(main, "pipeline", broken)
    app_id = new_application(staff)
    upload(staff, app_id, jpeg())
    [summary] = staff.get("/staff/applications").json()
    assert summary["attention"] == ["FAILED"]


def test_detail_has_extractions_and_packet_flags(
    staff: TestClient, names: FakeResults
) -> None:
    names["passport"] = "ALEX JORDAN EXAMPLE"
    names["utility_bill"] = "MORGAN SAMPLE"
    app_id = new_application(staff)
    first = upload(staff, app_id, jpeg(), "passport").json()["id"]
    second = upload(staff, app_id, jpeg(), "utility_bill").json()["id"]

    body = staff.get(f"/staff/applications/{app_id}").json()
    [flag] = body["packet_flags"]
    assert flag["code"] == "NAME_MISMATCH"
    assert flag["document_ids"] == [first, second]
    passport = body["documents"][0]["extraction"]["document"]
    assert passport["full_name"]["value"] == "ALEX JORDAN EXAMPLE"
    created = datetime.fromisoformat(body["created_at"])
    assert datetime.fromisoformat(body["expires_at"]) == created + storage.RETENTION

    [summary] = staff.get("/staff/applications").json()
    assert summary["attention"] == ["NAME_MISMATCH"]


def test_unknown_application_is_404(staff: TestClient) -> None:
    assert staff.get(f"/staff/applications/{'0' * 32}").status_code == 404


# --- images ----------------------------------------------------------------


def test_image_is_served_to_staff_only(staff: TestClient) -> None:
    app_id = new_application(staff)
    doc_id = upload(staff, app_id, jpeg()).json()["id"]
    path = f"/staff/applications/{app_id}/documents/{doc_id}/image"

    response = staff.get(path)
    assert response.status_code == 200
    assert response.headers["content-type"] == "image/jpeg"
    assert response.headers["cache-control"] == "no-store"
    assert response.content == storage.image_path(app_id, doc_id).read_bytes()

    assert anonymous(staff).get(path).status_code == 401


def test_image_must_belong_to_the_application(staff: TestClient) -> None:
    first = new_application(staff)
    doc_id = upload(staff, first, jpeg()).json()["id"]
    other = new_application(staff)
    path = f"/staff/applications/{other}/documents/{doc_id}/image"
    assert staff.get(path).status_code == 404


# --- decisions -------------------------------------------------------------


def test_decisions_record_the_reviewer_and_keep_history(staff: TestClient) -> None:
    app_id = new_application(staff)
    url = f"/staff/applications/{app_id}/decision"

    staff.post(url, json={"outcome": "request_document", "reason": "blurry ID"})
    body = staff.post(url, json={"outcome": "approve", "reason": "  new ID ok  "})

    decisions = body.json()["decisions"]
    assert [d["outcome"] for d in decisions] == ["request_document", "approve"]
    assert decisions[-1]["reviewer"] == USER
    assert decisions[-1]["reason"] == "new ID ok"
    decided = datetime.fromisoformat(decisions[-1]["decided_at"])
    assert datetime.now(UTC) - decided < timedelta(minutes=1)
    [summary] = staff.get("/staff/applications").json()
    assert summary["decision"]["outcome"] == "approve"


@pytest.mark.parametrize(
    "body",
    [
        {"outcome": "maybe", "reason": "not sure"},
        {"outcome": "approve", "reason": "ok"},
        {"outcome": "approve"},
        {"outcome": "approve", "reason": "fine", "reviewer": "someone else"},
    ],
)
def test_bad_decisions_are_rejected(staff: TestClient, body: dict) -> None:
    app_id = new_application(staff)
    response = staff.post(f"/staff/applications/{app_id}/decision", json=body)
    assert response.status_code == 422


def test_decision_must_be_json(staff: TestClient) -> None:
    app_id = new_application(staff)
    response = staff.post(
        f"/staff/applications/{app_id}/decision",
        data={"outcome": "approve", "reason": "fine"},
    )
    assert response.status_code == 415


def test_decision_on_unknown_application_is_404(staff: TestClient) -> None:
    response = staff.post(
        f"/staff/applications/{'0' * 32}/decision",
        json={"outcome": "approve", "reason": "fine"},
    )
    assert response.status_code == 404


def test_old_records_without_decisions_still_load(uploads: Path) -> None:
    app = storage.create_application("Fictionland")
    path = uploads / app.id / "application.json"
    data = json.loads(path.read_text())
    del data["decisions"]
    path.write_text(json.dumps(data))
    loaded = storage.load_application(app.id)
    assert loaded is not None and loaded.decisions == []


def test_reviewer_dashboard_is_served(client: TestClient) -> None:
    page = client.get("/reviewer/")
    assert page.status_code == 200
    assert "Reviewer dashboard" in page.text
