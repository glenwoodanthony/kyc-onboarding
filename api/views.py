"""What each audience sees of an application.

- Applicants (`applicant_view`) get each document's status and a plain message, and
  a notice when their documents disagree. Never an extracted value, raw text or
  flag message: anyone holding the application id can read this view.
- Reviewers (`staff_view`, `staff_summary`) get everything, plus the packet flags
  and the decision history. Those are served only behind login (api/reviewer.py).
"""

import logging
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, ValidationError

from api import storage
from api.schemas import DocumentType, FlagCode, KYCPacket

logger = logging.getLogger(__name__)

DOCUMENT_LABELS: dict[str, str] = {
    "national_id": "national ID card",
    "passport": "passport",
    "drivers_permit": "driver's permit",
    "birth_certificate": "birth certificate",
    "utility_bill": "utility bill",
    "payslip": "payslip",
    "address_letter": "proof-of-address letter",
}

MISMATCH_NOTICE = (
    "The details on your documents don't all match. If your name has changed, "
    "our team may ask for proof such as a marriage certificate."
)


# --- packet flags ----------------------------------------------------------


class PacketFlag(BaseModel):
    code: FlagCode
    message: str
    document_ids: list[str]


def packet_flags(application: storage.Application) -> list[PacketFlag]:
    """Cross-document checks (names, dates of birth) over the documents read so far."""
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


def document_flag_codes(doc: storage.DocumentRecord) -> list[str]:
    if not doc.extraction:
        return []
    return [f["code"] for f in doc.extraction["document"].get("flags", [])]


# --- applicant view --------------------------------------------------------

ApplicantState = Literal["processing", "done", "review", "failed"]


class ApplicantDocument(BaseModel):
    id: str
    document_type: DocumentType
    status: storage.DocumentStatus
    uploaded_at: datetime
    state: ApplicantState
    message: str


class ApplicantView(BaseModel):
    id: str
    country: str
    created_at: datetime
    documents: list[ApplicantDocument]
    notices: list[str] = Field(default_factory=list)


def applicant_status(doc: storage.DocumentRecord) -> tuple[ApplicantState, str]:
    if doc.status == "processing":
        return "processing", "This can take a minute or two."
    if doc.status == "failed":
        return "failed", doc.error or "Please upload it again."
    codes = document_flag_codes(doc)
    if FlagCode.EXTRACTION_FAILED in codes:
        return "failed", "We couldn't read it. Try a clearer photo."
    if FlagCode.DOCUMENT_TYPE_MISMATCH in codes:
        label = DOCUMENT_LABELS[doc.document_type]
        return "review", f"This doesn't look like a {label}."
    if FlagCode.DOCUMENT_EXPIRED in codes:
        return "review", "This document has expired."
    if codes:
        return "review", "Our team will review it."
    return "done", "Read successfully."


def applicant_document(doc: storage.DocumentRecord) -> ApplicantDocument:
    state, message = applicant_status(doc)
    return ApplicantDocument(
        id=doc.id,
        document_type=doc.document_type,
        status=doc.status,
        uploaded_at=doc.uploaded_at,
        state=state,
        message=message,
    )


def applicant_view(application: storage.Application) -> ApplicantView:
    mismatch = any(
        f.code in (FlagCode.NAME_MISMATCH, FlagCode.DOB_MISMATCH)
        for f in packet_flags(application)
    )
    return ApplicantView(
        id=application.id,
        country=application.country,
        created_at=application.created_at,
        documents=[applicant_document(d) for d in application.documents],
        notices=[MISMATCH_NOTICE] if mismatch else [],
    )


# --- staff views -----------------------------------------------------------


class StaffView(BaseModel):
    id: str
    country: str
    created_at: datetime
    expires_at: datetime
    documents: list[storage.DocumentRecord]
    decisions: list[storage.Decision]
    packet_flags: list[PacketFlag]


def staff_view(application: storage.Application) -> StaffView:
    return StaffView(
        id=application.id,
        country=application.country,
        created_at=application.created_at,
        expires_at=application.expires_at,
        documents=application.documents,
        decisions=application.decisions,
        packet_flags=packet_flags(application),
    )


class StaffSummary(BaseModel):
    id: str
    country: str
    created_at: datetime
    expires_at: datetime
    documents: dict[storage.DocumentStatus, int]
    document_types: list[DocumentType]
    # Flag codes from the documents and the packet, plus FAILED and PROCESSING for
    # documents that failed or are still being read. Empty means nothing to look at.
    attention: list[str]
    decision: storage.Decision | None


def staff_summary(application: storage.Application) -> StaffSummary:
    counts: dict[storage.DocumentStatus, int] = {
        "processing": 0,
        "done": 0,
        "failed": 0,
    }
    attention: set[str] = set()
    for doc in application.documents:
        counts[doc.status] += 1
        attention.update(document_flag_codes(doc))
        if doc.status in ("failed", "processing"):
            attention.add(doc.status.upper())
    attention.update(f.code for f in packet_flags(application))
    return StaffSummary(
        id=application.id,
        country=application.country,
        created_at=application.created_at,
        expires_at=application.expires_at,
        documents=counts,
        document_types=[d.document_type for d in application.documents],
        attention=sorted(attention),
        decision=application.decisions[-1] if application.decisions else None,
    )


def queue_order(summary: StaffSummary) -> tuple[int, datetime]:
    """Undecided with something to look at, then other undecided, then decided."""
    if summary.decision is not None:
        group = 2
    elif summary.attention:
        group = 0
    else:
        group = 1
    return group, summary.created_at
