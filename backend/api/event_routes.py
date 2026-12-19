from __future__ import annotations

import json
from pathlib import Path
from typing import List

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from backend.api.schemas import RiskEventOut, TeacherReviewCreate, TeacherReviewOut, AlertListItemOut
from backend.auth.dependencies import get_current_user
from backend.database.models import AuditLog, MonitoringSession, RiskEvent, TeacherReview, Track, User
from backend.database.session import get_db
# Reused, not re-implemented: the same keyword-based policy retrieval the
# RAG explanation prompt is built from (backend/api/rag_routes.py), exposed
# here so the frontend's decision-chain/investigation view can show the
# retrieved policy context on its own, even before/without generating a
# full RAG explanation.
from backend.api.rag_routes import _retrieve_relevant_policy_sources

router = APIRouter(prefix="/events", tags=["events"])

VALID_DECISIONS = {"CONFIRMED_CHEATING", "SUSPICIOUS_FURTHER_REVIEW", "DISMISSED_FALSE_ALARM"}


def _assert_owns_event(db: Session, event: RiskEvent, user: User) -> None:
    session = db.query(MonitoringSession).filter(MonitoringSession.id == event.session_id).first()
    if session is None or session.teacher_id != user.id:
        raise HTTPException(status_code=404, detail="Event not found")


@router.get("/session/{session_id}", response_model=List[RiskEventOut])
def list_events_for_session(
    session_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    session = db.query(MonitoringSession).filter(MonitoringSession.id == session_id).first()
    if session is None or session.teacher_id != current_user.id:
        raise HTTPException(status_code=404, detail="Session not found")
    return db.query(RiskEvent).filter(RiskEvent.session_id == session_id).order_by(RiskEvent.start_video_ts).all()


@router.get("/all", response_model=List[AlertListItemOut])
def list_all_alerts(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Powers the Alerts sidebar page — every real, persisted event across
    ALL of this teacher's sessions, joined with its session's context.
    Never invents an alert; this is a read of exactly the same RiskEvent
    rows the per-session dashboard alert panel reads. Registered as a
    static "/all" path, not "/{event_id}", so it can't collide with a real
    event id."""
    sessions_by_id = {
        s.id: s for s in db.query(MonitoringSession).filter(MonitoringSession.teacher_id == current_user.id).all()
    }
    if not sessions_by_id:
        return []
    # Same canonical-identity rule as everywhere else: an event belonging
    # to a track an examiner confirmed as TEACHER/INVIGILATOR is excluded
    # from the student-facing Alerts view (their data is preserved in the
    # database, just not surfaced here as a "student alert").
    non_student_keys = set()
    for session_id in sessions_by_id:
        for t in db.query(Track).filter(Track.session_id == session_id).all():
            if not t.counts_as_student:
                non_student_keys.add((session_id, t.track_label.replace("Student-", "", 1)))

    events = (
        db.query(RiskEvent)
        .filter(RiskEvent.session_id.in_(list(sessions_by_id.keys())))
        .order_by(RiskEvent.start_video_ts.desc())
        .all()
    )
    items = []
    for e in events:
        session = sessions_by_id.get(e.session_id)
        if session is None:
            continue
        if (e.session_id, e.stable_track_id) in non_student_keys:
            continue
        items.append(AlertListItemOut(
            event_id=e.id, session_id=e.session_id, session_started_at=session.started_at,
            session_name=session.session_name,
            video_name=Path(session.source_reference).name if session.source_reference else "",
            mode=session.mode, track_id=e.stable_track_id, risk_level=e.risk_level,
            start_video_ts=e.start_video_ts, end_video_ts=e.end_video_ts,
            reasons=e.reasons, has_evidence=e.has_evidence, status=e.status,
        ))
    return items


@router.get("/{event_id}", response_model=RiskEventOut)
def get_event(event_id: str, db: Session = Depends(get_db), current_user: User = Depends(get_current_user)):
    event = db.query(RiskEvent).filter(RiskEvent.id == event_id).first()
    if event is None:
        raise HTTPException(status_code=404, detail="Event not found")
    _assert_owns_event(db, event, current_user)
    return event


@router.post("/{event_id}/review", response_model=TeacherReviewOut)
def review_event(
    event_id: str,
    payload: TeacherReviewCreate,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Records the teacher's decision SEPARATELY from the AI event (spec §44)
    — the original event row (risk_level, peak_score, ai_reasons_json) is
    never modified here."""
    if payload.decision not in VALID_DECISIONS:
        raise HTTPException(status_code=422, detail=f"decision must be one of {sorted(VALID_DECISIONS)}")

    event = db.query(RiskEvent).filter(RiskEvent.id == event_id).first()
    if event is None:
        raise HTTPException(status_code=404, detail="Event not found")
    _assert_owns_event(db, event, current_user)

    existing = db.query(TeacherReview).filter(TeacherReview.event_id == event_id).first()
    if existing is not None:
        raise HTTPException(status_code=409, detail="Event already reviewed; reviews are immutable")

    review = TeacherReview(
        event_id=event_id,
        reviewer_id=current_user.id,
        decision=payload.decision,
        reason=payload.reason,
    )
    db.add(review)

    audit = AuditLog(
        session_id=event.session_id,
        event_id=event_id,
        actor_id=current_user.id,
        action="TEACHER_REVIEW",
        details_json=json.dumps({"decision": payload.decision, "reason": payload.reason}),
    )
    db.add(audit)

    db.commit()
    db.refresh(review)
    return review


@router.get("/{event_id}/evidence.jpg")
def get_event_evidence_image(
    event_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Serves the real evidence snapshot captured at the moment this event
    closed (backend/services/evidence_capture.py) — the actual frame/bbox
    the pipeline computed, never a placeholder or unrelated image. 404s
    honestly if no snapshot was ever captured for this event (e.g. it was
    force-closed at end-of-video with no current frame available)."""
    event = db.query(RiskEvent).filter(RiskEvent.id == event_id).first()
    if event is None:
        raise HTTPException(status_code=404, detail="Event not found")
    _assert_owns_event(db, event, current_user)
    if event.evidence is None or not event.evidence.snapshot_path or not Path(event.evidence.snapshot_path).exists():
        raise HTTPException(status_code=404, detail="No evidence snapshot was captured for this event")
    return FileResponse(event.evidence.snapshot_path, media_type="image/jpeg")


@router.get("/{event_id}/policy")
def get_event_policy_context(
    event_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Returns the real retrieved IUB policy source(s) applicable to this
    event, if any — the same retrieval the RAG explanation prompt uses
    (backend/api/rag_routes.py::_retrieve_relevant_policy_sources), exposed
    directly so the frontend can show a "Policy" step even for events that
    haven't had a RAG explanation generated yet. Returns an empty list
    (never a fabricated policy) when nothing genuinely matched."""
    event = db.query(RiskEvent).filter(RiskEvent.id == event_id).first()
    if event is None:
        raise HTTPException(status_code=404, detail="Event not found")
    _assert_owns_event(db, event, current_user)
    sources = _retrieve_relevant_policy_sources(event)
    return {
        "event_id": event_id,
        "policy_sources": [
            {"source_id": s["source_id"], "title": s["title"], "status": s["status"], "content": s["content"]}
            for s in sources
        ],
    }
