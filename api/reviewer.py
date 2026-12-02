"""Staff API for the reviewer dashboard (reviewer/), mounted under /staff.

Every route except login needs a signed-in reviewer (api.auth). Every POST must be
JSON. Applications, images and decisions are deleted with the application after
storage.RETENTION.
"""

import logging
from datetime import UTC, datetime
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from fastapi import Path as PathParam
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field

from api import auth, storage
from api.views import StaffSummary, StaffView, queue_order, staff_summary, staff_view

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/staff", tags=["staff"])

Id = Annotated[str, PathParam(pattern=storage.ID_PATTERN)]
Json = Depends(auth.require_json)


class Login(BaseModel):
    model_config = ConfigDict(extra="forbid")

    username: Annotated[str, Field(min_length=1, max_length=100)]
    password: Annotated[str, Field(min_length=1, max_length=1000)]


class Me(BaseModel):
    username: str


class NewDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    outcome: storage.Outcome
    reason: Annotated[str, Field(min_length=3, max_length=1000)]


def _get_or_404(app_id: str) -> storage.Application:
    application = storage.load_application(app_id)
    if application is None:
        raise HTTPException(404, "application not found")
    return application


@router.post("/login", dependencies=[Json])
def login(
    body: Login,
    request: Request,
    response: Response,
    config: Annotated[auth.Configured, Depends(auth.configured)],
) -> Me:
    username = body.username.strip()
    if auth.is_locked(username):
        raise HTTPException(429, "too many failed attempts; try again in 15 minutes")
    stored = config.reviewers.get(username)
    # Hash even for an unknown user, so timing doesn't reveal who exists.
    valid = auth.verify_password(body.password, stored or auth.DUMMY_HASH)
    if stored is None or not valid:
        auth.record_failure(username)
        logger.warning("failed reviewer login for %r", username)
        raise HTTPException(401, "wrong username or password")
    auth.clear_failures(username)
    auth.set_session_cookie(
        response, request, auth.make_session(username, config.secret)
    )
    logger.info("reviewer %r signed in", username)
    return Me(username=username)


@router.post("/logout", dependencies=[Json])
def logout(response: Response) -> None:
    auth.clear_session_cookie(response)


@router.get("/me")
def me(reviewer: auth.Reviewer) -> Me:
    return Me(username=reviewer)


@router.get("/applications")
def list_applications(_: auth.Reviewer) -> list[StaffSummary]:
    summaries = [staff_summary(a) for a in storage.list_applications()]
    return sorted(summaries, key=queue_order)


@router.get("/applications/{app_id}")
def get_application(app_id: Id, _: auth.Reviewer) -> StaffView:
    return staff_view(_get_or_404(app_id))


@router.get("/applications/{app_id}/documents/{doc_id}/image")
def get_image(app_id: Id, doc_id: Id, _: auth.Reviewer) -> FileResponse:
    application = _get_or_404(app_id)
    if not any(d.id == doc_id for d in application.documents):
        raise HTTPException(404, "document not found")
    path = storage.image_path(app_id, doc_id)
    if not path.is_file():
        raise HTTPException(404, "image not found")
    return FileResponse(
        path,
        media_type="image/jpeg",
        headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"},
    )


@router.post("/applications/{app_id}/decision", dependencies=[Json])
def decide(app_id: Id, body: NewDecision, reviewer: auth.Reviewer) -> StaffView:
    decision = storage.Decision(
        outcome=body.outcome,
        reason=body.reason.strip(),
        reviewer=reviewer,
        decided_at=datetime.now(UTC),
    )
    application = storage.add_decision(app_id, decision)
    if application is None:
        raise HTTPException(404, "application not found")
    logger.info("reviewer %r: %s on application %s", reviewer, body.outcome, app_id)
    return staff_view(application)
