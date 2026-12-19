from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import List

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from backend.api.schemas import (
    SessionCreate, SessionOut, SessionSummaryOut, TrackOut, TimelineSegmentOut,
    SessionHistoryItemOut, SessionHistoryPageOut, SessionTimelineDataOut, TrackTimelineOut, StateSnapshotOut,
)
from backend.auth.dependencies import get_current_user
from backend.database.models import BehaviorObservation, MonitoringSession, RiskEvent, StateSnapshot, Track, User
from backend.database.session import get_db

router = APIRouter(prefix="/sessions", tags=["sessions"])

VALID_MODES = {"CLASSROOM_MODE", "EXAM_MODE"}
VALID_SOURCE_TYPES = {"UPLOADED_VIDEO", "WEBCAM", "RTSP"}
VALID_ANALYSIS_PROFILES = {"fast_cpu", "balanced_cpu", "high_accuracy"}


@router.post("", response_model=SessionOut, status_code=201)
def create_session(
    payload: SessionCreate,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    if payload.mode not in VALID_MODES:
        raise HTTPException(status_code=422, detail=f"mode must be one of {sorted(VALID_MODES)}")
    if payload.source_type not in VALID_SOURCE_TYPES:
        raise HTTPException(status_code=422, detail=f"source_type must be one of {sorted(VALID_SOURCE_TYPES)}")
    analysis_profile = payload.analysis_profile or "balanced_cpu"
    if analysis_profile not in VALID_ANALYSIS_PROFILES:
        raise HTTPException(status_code=422, detail=f"analysis_profile must be one of {sorted(VALID_ANALYSIS_PROFILES)}")
    if payload.class_id is not None:
        from backend.database.models import ClassRoom
        class_room = db.query(ClassRoom).filter(ClassRoom.id == payload.class_id).first()
        if class_room is None or class_room.teacher_id != current_user.id:
            raise HTTPException(status_code=404, detail="Class not found")

    session = MonitoringSession(
        teacher_id=current_user.id,
        class_id=payload.class_id,
        mode=payload.mode,
        source_type=payload.source_type,
        session_name=(payload.session_name or "").strip()[:200] or None,
        source_reference=payload.source_reference,
        analysis_profile=analysis_profile,
        status="RUNNING",
    )
    db.add(session)
    db.commit()
    db.refresh(session)
    return session


@router.get("", response_model=List[SessionOut])
def list_sessions(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    return (
        db.query(MonitoringSession)
        .filter(MonitoringSession.teacher_id == current_user.id)
        .order_by(MonitoringSession.started_at.desc())
        .all()
    )


def _safe_file_exists(p_str: str | None) -> bool:
    if not p_str:
        return False
    try:
        p = Path(p_str)
        return p.exists() and p.is_file() and p.stat().st_size > 0
    except Exception:
        return False


@router.get("/history", response_model=SessionHistoryPageOut)
def list_session_history(
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Powers the Session History page — one real, backend-aggregated
    summary row per session, all derived from persisted Track/RiskEvent
    rows (never raw tracker ids, never a frontend-only reconstruction).
    Registered BEFORE /{session_id} below so "history" is never swallowed
    as a session_id path parameter."""
    # Direct Python callers (tests and internal jobs) do not pass FastAPI's
    # Query defaults, so unwrap those marker objects safely.
    if not isinstance(page, int):
        page = 1
    if not isinstance(page_size, int):
        page_size = 20
    query = (
        db.query(MonitoringSession)
        .filter(MonitoringSession.teacher_id == current_user.id)
        .order_by(MonitoringSession.started_at.desc(), MonitoringSession.id.desc())
    )
    total = query.count()
    sessions = query.offset((page - 1) * page_size).limit(page_size).all()
    items = []
    for session in sessions:
        try:
            all_tracks = db.query(Track).filter(Track.session_id == session.id).all()
            tracks = [t for t in all_tracks if t.counts_as_student]
            student_ids = {t.track_label.replace("Student-", "", 1) for t in tracks}
            events = [
                e for e in db.query(RiskEvent).filter(RiskEvent.session_id == session.id).all()
                if e.stable_track_id in student_ids
            ]
            focused = sum(1 for t in tracks if (t.latest_risk_level or "UNCERTAIN") == "LOW")
            suspicious = sum(1 for t in tracks if t.latest_risk_level == "MEDIUM")
            high_risk = sum(1 for t in tracks if t.latest_risk_level in ("HIGH", "CRITICAL"))
            weight_sum = sum(
                {"MEDIUM": 1, "HIGH": 2, "CRITICAL": 3}.get(t.latest_risk_level, 0) for t in tracks
            )
            risk_score_percent = (weight_sum / (len(tracks) * 3) * 100) if tracks else 0.0
            has_output = _safe_file_exists(session.output_video_path)
            has_csv = _safe_file_exists(session.csv_report_path)
            dur = max((t.last_seen_video_ts for t in tracks), default=0.0)
            if dur == 0.0 and session.ended_at and session.started_at:
                dur = max(0.0, (session.ended_at - session.started_at).total_seconds())

            video_name = ""
            if session.source_reference:
                try:
                    video_name = Path(session.source_reference).name
                except Exception:
                    video_name = str(session.source_reference)

            items.append(SessionHistoryItemOut(
                id=session.id,
                mode=session.mode or "CLASSROOM_MODE",
                source_type=session.source_type or "UPLOADED_VIDEO",
                status=session.status or "COMPLETED",
                analysis_profile=session.analysis_profile or "balanced_cpu",
                started_at=session.started_at,
                ended_at=session.ended_at,
                session_name=session.session_name,
                video_name=video_name or "",
                duration_seconds=dur,
                student_count=len(tracks),
                event_count=len(events),
                focused_count=focused,
                suspicious_count=suspicious,
                high_risk_count=high_risk,
                risk_score_percent=round(risk_score_percent, 1),
                has_output_video=has_output,
                has_csv_report=has_csv,
            ))
        except Exception:
            video_name = ""
            if session.source_reference:
                try:
                    video_name = Path(session.source_reference).name
                except Exception:
                    video_name = str(session.source_reference)
            items.append(SessionHistoryItemOut(
                id=session.id,
                mode=session.mode or "CLASSROOM_MODE",
                source_type=session.source_type or "UPLOADED_VIDEO",
                status=session.status or "COMPLETED",
                analysis_profile=session.analysis_profile or "balanced_cpu",
                started_at=session.started_at,
                ended_at=session.ended_at,
                session_name=session.session_name,
                video_name=video_name or "",
                duration_seconds=0.0,
                student_count=0,
                event_count=0,
                focused_count=0,
                suspicious_count=0,
                high_risk_count=0,
                risk_score_percent=0.0,
                has_output_video=False,
                has_csv_report=False,
            ))
    total_pages = (total + page_size - 1) // page_size if total else 0
    return SessionHistoryPageOut(items=items, total=total, page=page,
                                 page_size=page_size, total_pages=total_pages)


@router.get("/{session_id}", response_model=SessionOut)
def get_session(
    session_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    session = db.query(MonitoringSession).filter(MonitoringSession.id == session_id).first()
    if session is None or session.teacher_id != current_user.id:
        raise HTTPException(status_code=404, detail="Session not found")
    return session


@router.post("/{session_id}/end", response_model=SessionOut)
def end_session(
    session_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    session = db.query(MonitoringSession).filter(MonitoringSession.id == session_id).first()
    if session is None or session.teacher_id != current_user.id:
        raise HTTPException(status_code=404, detail="Session not found")
    session.status = "COMPLETED"
    session.ended_at = dt.datetime.utcnow()
    db.commit()
    db.refresh(session)
    return session


def _owned_session_or_404(db: Session, session_id: str, current_user: User) -> MonitoringSession:
    session = db.query(MonitoringSession).filter(MonitoringSession.id == session_id).first()
    if session is None or session.teacher_id != current_user.id:
        raise HTTPException(status_code=404, detail="Session not found")
    return session


@router.get("/{session_id}/students", response_model=List[TrackOut])
def list_session_students(
    session_id: str,
    include_non_students: bool = False,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """The real, backend-connected per-student roster for this session —
    dominant/last behavior and latest risk come from the genuine
    per-frame counters accumulated in backend/services/pose_primary_orchestrator.py,
    never fabricated here. Excludes any identity an examiner has confirmed
    as TEACHER/INVIGILATOR by default (Track.counts_as_student) — their
    observations are preserved, never deleted, but don't appear as a
    "student" here or count toward student_count/risk statistics anywhere
    else. Pass include_non_students=true for an audit view that shows
    everyone actually detected, roles and all."""
    _owned_session_or_404(db, session_id, current_user)
    tracks = db.query(Track).filter(Track.session_id == session_id).order_by(Track.track_label).all()
    if not include_non_students:
        tracks = [t for t in tracks if t.counts_as_student]
    return tracks


@router.post("/{session_id}/tracks/{track_id}/role")
def set_track_role(
    session_id: str,
    track_id: str,
    role: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Examiner confirmation workflow: sets a canonical identity's role
    (STUDENT/TEACHER/INVIGILATOR/UNKNOWN). This NEVER deletes the Track row
    or any of its observations/events — it only changes whether
    Track.counts_as_student is True, which every student-count/risk
    aggregation below reads from. Human-confirmed, not auto-detected —
    see Track.role's comment in backend/database/models.py for why no
    automatic "this looks like a teacher" heuristic is applied."""
    if role not in ("STUDENT", "TEACHER", "INVIGILATOR", "UNKNOWN"):
        raise HTTPException(status_code=400, detail="role must be one of STUDENT, TEACHER, INVIGILATOR, UNKNOWN")
    _owned_session_or_404(db, session_id, current_user)
    track = db.query(Track).filter(Track.session_id == session_id, Track.track_label == f"Student-{track_id}").first()
    if track is None:
        raise HTTPException(status_code=404, detail="Student not found in this session")
    track.role = role
    db.commit()
    return {"track_id": track_id, "role": role}


@router.get("/{session_id}/summary", response_model=SessionSummaryOut)
def get_session_summary(
    session_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Real, backend-aggregated session overview — every number here is
    derived from persisted Track/RiskEvent rows, never estimated. Powers
    the "Analysis Complete" / classroom-overview / classroom-risk sections
    of the report and dashboard views. Excludes confirmed TEACHER/
    INVIGILATOR identities from every count, per Track.counts_as_student —
    their events remain queryable via /events/session/{id} for audit, but
    never inflate student statistics."""
    session = _owned_session_or_404(db, session_id, current_user)
    all_tracks = db.query(Track).filter(Track.session_id == session_id).all()
    tracks = [t for t in all_tracks if t.counts_as_student]
    student_ids = {t.track_label.replace("Student-", "", 1) for t in tracks}
    all_events = db.query(RiskEvent).filter(RiskEvent.session_id == session_id).all()
    events = [e for e in all_events if e.stable_track_id in student_ids]

    risk_counts: dict = {}
    for t in tracks:
        level = t.latest_risk_level or "UNCERTAIN"
        risk_counts[level] = risk_counts.get(level, 0) + 1

    behavior_distribution: dict = {}
    for t in tracks:
        for behavior, count in t.behavior_counts.items():
            behavior_distribution[behavior] = behavior_distribution.get(behavior, 0) + count

    duration_seconds = max((t.last_seen_video_ts for t in tracks), default=0.0)

    ai_flagged = human_confirmed = human_dismissed = human_further_review = 0
    for e in events:
        review = e.review  # TeacherReview relationship — None until an examiner acts
        if review is None:
            ai_flagged += 1
        elif review.decision == "CONFIRMED_CHEATING":
            human_confirmed += 1
        elif review.decision == "DISMISSED_FALSE_ALARM":
            human_dismissed += 1
        elif review.decision == "SUSPICIOUS_FURTHER_REVIEW":
            human_further_review += 1

    return SessionSummaryOut(
        session_id=session_id,
        status=session.status,
        frames_processed=session.frames_processed or 0,
        student_count=len(tracks),
        event_count=len(events),
        duration_seconds=duration_seconds,
        risk_counts=risk_counts,
        behavior_distribution=behavior_distribution,
        ai_flagged_count=ai_flagged,
        human_confirmed_count=human_confirmed,
        human_dismissed_count=human_dismissed,
        human_further_review_count=human_further_review,
    )


@router.get("/{session_id}/timeline-data", response_model=SessionTimelineDataOut)
def get_session_timeline_data(
    session_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Everything progressive replay needs in ONE call: every confirmed
    student's full per-frame StateSnapshot series plus the complete event
    list. Fetched exactly once after processing completes — the frontend
    then reconstructs "state at timestamp T" for any playback position
    purely from this already-computed data. No further backend calls, no
    re-inference, matching the product requirement precisely. Excludes
    confirmed TEACHER/INVIGILATOR tracks, same as /students and /summary."""
    _owned_session_or_404(db, session_id, current_user)
    all_tracks = db.query(Track).filter(Track.session_id == session_id).order_by(Track.track_label).all()
    tracks = [t for t in all_tracks if t.counts_as_student]
    student_ids = {t.track_label.replace("Student-", "", 1) for t in tracks}

    snapshots_by_track: dict = {}
    for s in db.query(StateSnapshot).filter(StateSnapshot.session_id == session_id).order_by(StateSnapshot.video_ts).all():
        if s.track_id in student_ids:
            snapshots_by_track.setdefault(s.track_id, []).append(s)

    events = [
        e for e in db.query(RiskEvent).filter(RiskEvent.session_id == session_id).order_by(RiskEvent.start_video_ts).all()
        if e.stable_track_id in student_ids
    ]

    track_timelines = []
    for t in tracks:
        external_id = t.track_label.replace("Student-", "", 1)
        track_timelines.append(TrackTimelineOut(
            track_id=external_id, track_label=t.track_label, role=t.role,
            first_seen_video_ts=t.first_seen_video_ts, last_seen_video_ts=t.last_seen_video_ts,
            snapshots=snapshots_by_track.get(external_id, []),
        ))

    return SessionTimelineDataOut(
        session_id=session_id,
        duration_seconds=max((t.last_seen_video_ts for t in tracks), default=0.0),
        tracks=track_timelines,
        events=events,
    )


@router.get("/{session_id}/tracks/{track_id}/timeline", response_model=List[TimelineSegmentOut])
def get_track_behavior_timeline(
    session_id: str,
    track_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Reconstructs a real behavior timeline from the sparse, transition-only
    BehaviorObservation log (backend/services/pose_primary_orchestrator.py)
    — each returned segment is [start_ts, end_ts) for one observed behavior.
    The final segment's end_ts is the track's last_seen_video_ts (real, not
    guessed). Returns an empty list (never a fabricated timeline) if no
    observations were recorded for this track."""
    session = _owned_session_or_404(db, session_id, current_user)
    observations = (
        db.query(BehaviorObservation)
        .filter(BehaviorObservation.session_id == session_id, BehaviorObservation.track_id == track_id)
        .order_by(BehaviorObservation.video_ts)
        .all()
    )
    if not observations:
        return []
    track = (
        db.query(Track)
        .filter(Track.session_id == session_id, Track.track_label == f"Student-{track_id}")
        .first()
    )
    final_ts = track.last_seen_video_ts if track is not None else observations[-1].video_ts
    segments = []
    for i, obs in enumerate(observations):
        end_ts = observations[i + 1].video_ts if i + 1 < len(observations) else final_ts
        segments.append(TimelineSegmentOut(behavior=obs.behavior, start_ts=obs.video_ts, end_ts=end_ts))
    return segments
