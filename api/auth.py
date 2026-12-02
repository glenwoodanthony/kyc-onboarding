"""Reviewer accounts and sessions for the staff dashboard.

- Accounts live in a JSON file, `{username: hash}`, at REVIEWERS_FILE (default
  `secrets/reviewers.json`, git-ignored). Add one with
  `uv run python scripts/add_reviewer.py USERNAME`. Hashes are stdlib scrypt.
- A login sets the `kyc_staff` cookie: the username and expiry, signed with HMAC-SHA256
  using SESSION_SECRET. It's HttpOnly and SameSite=Strict, and Secure over HTTPS.
  The reviewers file is re-read on every request, so removing a user ends their
  sessions at once.
- Without SESSION_SECRET or a reviewers file, staff endpoints answer 503; the
  applicant API is unaffected.
- Staff POSTs must be JSON (require_json). With SameSite=Strict, a form on another
  site can't submit them.
- Five failed logins for one username within LOCKOUT lock it for LOCKOUT (429).
  Counts are in memory, so a restart clears them.
"""

import base64
import hashlib
import hmac
import json
import os
import secrets
import threading
import time
from pathlib import Path
from typing import Annotated

from fastapi import Depends, HTTPException, Request, Response
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parent.parent

COOKIE_NAME = "kyc_staff"
SESSION_SECONDS = 8 * 60 * 60
MIN_SECRET_LENGTH = 32
MIN_PASSWORD_LENGTH = 12

MAX_FAILURES = 5
LOCKOUT_SECONDS = 15 * 60

# scrypt cost: about 50 ms and 16 MB per hash.
SCRYPT_N = 2**14
SCRYPT_R = 8
SCRYPT_P = 1


class AuthSettings(BaseSettings):
    """Read from the environment, then from <repo>/.env."""

    model_config = SettingsConfigDict(env_file=ROOT / ".env", extra="ignore")

    session_secret: str | None = None
    reviewers_file: Path = Field(default=ROOT / "secrets" / "reviewers.json")


def get_settings() -> AuthSettings:
    # Not cached: tests change the environment, and reading it is cheap.
    return AuthSettings()


# --- passwords -------------------------------------------------------------


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.scrypt(
        password.encode("utf-8"), salt=salt, n=SCRYPT_N, r=SCRYPT_R, p=SCRYPT_P
    )
    return "$".join(
        [
            "scrypt",
            str(SCRYPT_N),
            str(SCRYPT_R),
            str(SCRYPT_P),
            base64.b64encode(salt).decode(),
            base64.b64encode(digest).decode(),
        ]
    )


def verify_password(password: str, stored: str) -> bool:
    try:
        scheme, n, r, p, salt, expected = stored.split("$")
        if scheme != "scrypt":
            return False
        digest = hashlib.scrypt(
            password.encode("utf-8"),
            salt=base64.b64decode(salt),
            n=int(n),
            r=int(r),
            p=int(p),
        )
        return hmac.compare_digest(digest, base64.b64decode(expected))
    except ValueError:
        return False


# Compared against when the username is unknown, so the reply takes as long as
# for a real user and timing doesn't reveal which usernames exist.
DUMMY_HASH = hash_password(secrets.token_hex(16))


def load_reviewers(path: Path) -> dict[str, str]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise TypeError("reviewers file must be a JSON object")
    return {str(k): str(v) for k, v in data.items()}


def save_reviewers(path: Path, reviewers: dict[str, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{secrets.token_hex(8)}.tmp")
    tmp.write_text(json.dumps(reviewers, indent=2, sort_keys=True) + "\n", "utf-8")
    os.replace(tmp, path)


# --- lockout ---------------------------------------------------------------

_failures: dict[str, list[float]] = {}
_failures_lock = threading.Lock()


def _recent_failures(username: str, now: float) -> list[float]:
    recent = [t for t in _failures.get(username, []) if now - t < LOCKOUT_SECONDS]
    _failures[username] = recent
    return recent


def is_locked(username: str, now: float | None = None) -> bool:
    with _failures_lock:
        return len(_recent_failures(username, now or time.time())) >= MAX_FAILURES


def record_failure(username: str, now: float | None = None) -> None:
    now = now or time.time()
    with _failures_lock:
        _recent_failures(username, now).append(now)


def clear_failures(username: str) -> None:
    with _failures_lock:
        _failures.pop(username, None)


# --- sessions --------------------------------------------------------------


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


def _unb64(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def _sign(payload: str, secret: str) -> str:
    return _b64(hmac.new(secret.encode(), payload.encode(), hashlib.sha256).digest())


def make_session(username: str, secret: str, now: float | None = None) -> str:
    expires = int((now or time.time()) + SESSION_SECONDS)
    payload = _b64(json.dumps({"u": username, "exp": expires}).encode())
    return f"{payload}.{_sign(payload, secret)}"


def read_session(token: str, secret: str, now: float | None = None) -> str | None:
    """The username in a valid, unexpired token, else None."""
    payload, _, signature = token.partition(".")
    if not hmac.compare_digest(signature.encode(), _sign(payload, secret).encode()):
        return None
    try:
        data = json.loads(_unb64(payload))
        username, expires = str(data["u"]), int(data["exp"])
    except (ValueError, KeyError, TypeError):
        return None
    return username if (now or time.time()) < expires else None


def _is_https(request: Request) -> bool:
    forwarded = request.headers.get("x-forwarded-proto", "")
    return request.url.scheme == "https" or forwarded.split(",")[0].strip() == "https"


def set_session_cookie(response: Response, request: Request, token: str) -> None:
    response.set_cookie(
        COOKIE_NAME,
        token,
        max_age=SESSION_SECONDS,
        httponly=True,
        samesite="strict",
        secure=_is_https(request),
        path="/",
    )


def clear_session_cookie(response: Response) -> None:
    response.delete_cookie(COOKIE_NAME, path="/", httponly=True, samesite="strict")


# --- FastAPI dependencies --------------------------------------------------


class Configured:
    """The session secret and the current reviewers, or 503 if login isn't set up."""

    def __init__(self, secret: str, reviewers: dict[str, str]) -> None:
        self.secret = secret
        self.reviewers = reviewers


def configured() -> Configured:
    settings = get_settings()
    secret = settings.session_secret
    try:
        reviewers = load_reviewers(settings.reviewers_file)
    except (OSError, ValueError, TypeError):
        reviewers = {}
    if not secret or len(secret) < MIN_SECRET_LENGTH or not reviewers:
        raise HTTPException(503, "reviewer login isn't set up")
    return Configured(secret, reviewers)


def require_reviewer(
    request: Request, config: Annotated[Configured, Depends(configured)]
) -> str:
    """The signed-in reviewer's username, or 401."""
    token = request.cookies.get(COOKIE_NAME)
    username = token and read_session(token, config.secret)
    if not username or username not in config.reviewers:
        raise HTTPException(401, "not signed in")
    return username


def require_json(request: Request) -> None:
    """Refuse non-JSON POSTs, which a cross-site HTML form could send."""
    content_type = request.headers.get("content-type", "")
    if content_type.split(";")[0].strip().lower() != "application/json":
        raise HTTPException(415, "send JSON")


Reviewer = Annotated[str, Depends(require_reviewer)]
