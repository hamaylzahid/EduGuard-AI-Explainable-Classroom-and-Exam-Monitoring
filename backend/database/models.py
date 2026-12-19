"""
SQLAlchemy ORM models (spec §37).

Structured, queryable relational schema — not a JSON blob dump. Every
teacher-facing decision is stored SEPARATELY from the AI-generated
assessment (spec §44): the original risk/evidence/explanation is never
overwritten by a teacher's decision.
"""
from __future__ import annotations

import datetime as dt
import uuid
from typing import Optional

from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
)
from sqlalchemy.orm import DeclarativeBase, relationship


def _uuid() -> str:
    return str(uuid.uuid4())


class Base(DeclarativeBase):
    pass


class User(Base):
    __tablename__ = "users"
    id = Column(String, primary_key=True, default=_uuid)
    email = Column(String, unique=True, nullable=False, index=True)
    hashed_password = Column(String, nullable=False)
    full_name = Column(String, nullable=True)
    role = Column(String, default="teacher")
    created_at = Column(DateTime, default=dt.datetime.utcnow)

    sessions = relationship("MonitoringSession", back_populates="teacher")


class ClassRoom(Base):
    """A course/class the teacher monitors sessions for. Kept simple and
    honest — no attendance roster/registrar integration exists, so
    `student_count` is a teacher-entered number, not derived from any
    student-identity system (the rest of the app deliberately uses
    anonymous track IDs, per spec §29)."""
    __tablename__ = "classes"
    id = Column(String, primary_key=True, default=_uuid)
    teacher_id = Column(String, ForeignKey("users.id"), nullable=False)
    name = Column(String, nullable=False)
    course = Column(String, nullable=True)
    room = Column(String, nullable=True)
    student_count = Column(Integer, nullable=True)
    created_at = Column(DateTime, default=dt.datetime.utcnow)

    sessions = relationship("MonitoringSession", back_populates="class_room")


class MonitoringSession(Base):
    __tablename__ = "sessions"
    id = Column(String, primary_key=True, default=_uuid)
    teacher_id = Column(String, ForeignKey("users.id"), nullable=False)
    class_id = Column(String, ForeignKey("classes.id"), nullable=True)  # nullable: sessions can exist without a class
    mode = Column(String, nullable=False)  # CLASSROOM_MODE | EXAM_MODE
    source_type = Column(String, nullable=False)  # UPLOADED_VIDEO | WEBCAM | RTSP
    session_name = Column(String(200), nullable=True)
    source_reference = Column(String, nullable=True)  # file path or stream URL
    analysis_profile = Column(String, nullable=True, default="balanced_cpu")  # fast_cpu | balanced_cpu | high_accuracy
    started_at = Column(DateTime, default=dt.datetime.utcnow)
    ended_at = Column(DateTime, nullable=True)
    status = Column(String, default="RUNNING")  # RUNNING | COMPLETED | FAILED
    frames_processed = Column(Integer, default=0)  # real counter, set once from the background loop's own frame_index
    output_video_path = Column(String, nullable=True)  # complete annotated output video, written once processing finishes — see pose_primary_video_routes.py
    csv_report_path = Column(String, nullable=True)  # generated once at completion — see backend/services/report_export.py

    teacher = relationship("User", back_populates="sessions")
    class_room = relationship("ClassRoom", back_populates="sessions")
    tracks = relationship("Track", back_populates="session")
    events = relationship("RiskEvent", back_populates="session")
    audit_logs = relationship("AuditLog", back_populates="session")


class Track(Base):
    __tablename__ = "tracks"
    id = Column(String, primary_key=True, default=_uuid)
    session_id = Column(String, ForeignKey("sessions.id"), nullable=False)
    track_label = Column(String, nullable=False)  # e.g. "Student-003" — anonymous, not a real name
    identity_state = Column(String, default="UNKNOWN")
    # Contextual ROLE (separate concept from identity_state above, which is
    # about optional face-recognition identity, spec §30). Defaults to
    # STUDENT — counts/risk/reporting behave exactly as before unless an
    # examiner explicitly confirms otherwise via
    # POST /sessions/{id}/tracks/{track_id}/role. No automatic "this is
    # probably a teacher" heuristic is applied — the product spec makes
    # that an optional "may", not a requirement, and this codebase's own
    # stated policy (see backend/behavior/schema.py) is to never invent
    # unvalidated heuristic thresholds; human confirmation is the only
    # thing that changes this value. Never deleted/hidden when set to
    # TEACHER/INVIGILATOR — see role in Track properties below.
    role = Column(String, default="STUDENT")  # STUDENT | TEACHER | INVIGILATOR | UNKNOWN
    first_seen_video_ts = Column(Float, nullable=False)
    last_seen_video_ts = Column(Float, nullable=False)

    # Real, incrementally-accumulated observation counters — updated once
    # per processed frame per track (backend/services/pose_primary_orchestrator.py).
    # NEVER fabricated/estimated: behavior_counts_json is a genuine tally of
    # how many processed frames this track was observed in each pose-primary
    # label, so "dominant_behavior" and classroom-wide behavior distribution
    # (backend/api/session_routes.py summary endpoint) both come from real
    # accumulated data, not a guess.
    last_behavior = Column(String, nullable=True)
    behavior_counts_json = Column(Text, nullable=True)  # JSON dict: {"Writing": 12, "Looking Away": 3, ...}
    latest_risk_level = Column(String, nullable=True)  # LOW|MEDIUM|HIGH|CRITICAL|UNCERTAIN, last computed value

    session = relationship("MonitoringSession", back_populates="tracks")
    events = relationship("RiskEvent", back_populates="track")

    @property
    def behavior_counts(self) -> dict:
        """Parsed view of behavior_counts_json. Read-only, never raises."""
        if not self.behavior_counts_json:
            return {}
        try:
            import json
            parsed = json.loads(self.behavior_counts_json)
            return parsed if isinstance(parsed, dict) else {}
        except (ValueError, TypeError):
            return {}

    @property
    def dominant_behavior(self) -> Optional[str]:
        """The behavior label this track was observed in most often, derived
        from the real behavior_counts tally above. Returns None (never a
        fabricated default) when no observations exist yet."""
        counts = self.behavior_counts
        if not counts:
            return None
        return max(counts.items(), key=lambda kv: kv[1])[0]

    @property
    def alert_count(self) -> int:
        """Real count of persisted RiskEvent rows for this track — not a
        cached/estimated number, evaluated live off the `events` relationship."""
        return len(self.events)

    @property
    def counts_as_student(self) -> bool:
        """False only once an examiner has explicitly confirmed this
        identity as TEACHER or INVIGILATOR — see the `role` column comment
        above. UNKNOWN and STUDENT both still count, matching the product
        requirement that nothing is excluded without human confirmation.
        Used consistently everywhere a student count/risk aggregate is
        computed (session_routes.py, report_export.py) so Student Table,
        Alerts, Reports, and session student_count never diverge."""
        return self.role not in ("TEACHER", "INVIGILATOR")


class BehaviorObservation(Base):
    """A REAL, sparse (transition-only) log of a track's observed
    pose-primary behavior over video time — inserted only when the
    behavior actually changes from the previous processed frame
    (backend/services/pose_primary_orchestrator.py), so it stays compact
    while still letting the frontend render a genuine behavior timeline
    (never a fabricated/interpolated one, per explicit product requirement)."""
    __tablename__ = "behavior_observations"
    id = Column(String, primary_key=True, default=_uuid)
    session_id = Column(String, ForeignKey("sessions.id"), nullable=False)
    track_id = Column(String, nullable=False)  # external tracker track_id (matches RiskEvent.stable_track_id), not Track.id
    video_ts = Column(Float, nullable=False)
    behavior = Column(String, nullable=False)


class StateSnapshot(Base):
    """Per-frame, per-confirmed-track record of {behavior, confidence,
    risk_level, risk_score} at a given video timestamp — the precomputed
    "timestamped analysis" that progressive replay reads from
    (frontend/dashboard.html). ONE ROW PER PROCESSED FRAME, unlike
    BehaviorObservation's transition-only sparsity above: replay needs
    continuous confidence/risk-score values (which fluctuate independent
    of the behavior label), not just label changes. This is the SAME
    computation already happening every frame in
    pose_primary_orchestrator.py — this table just keeps a real record of
    it instead of discarding it after the frame is processed, so replay
    can look up "what was true at timestamp T" with ZERO new inference,
    exactly reflecting the product requirement that nothing is
    recomputed during playback.
    Only written for CONFIRMED stable identities (same gate as Track row
    creation) — see PosePrimarySessionOrchestrator._confirm_identity."""
    __tablename__ = "state_snapshots"
    id = Column(String, primary_key=True, default=_uuid)
    session_id = Column(String, ForeignKey("sessions.id"), nullable=False)
    track_id = Column(String, nullable=False)  # external stable id, matches Track.track_label's "Student-<id>" and RiskEvent.stable_track_id
    video_ts = Column(Float, nullable=False)
    behavior = Column(String, nullable=False)
    confidence = Column(Float, nullable=True)  # see pose_primary_orchestrator.py's confidence-source comment — never fabricated when unavailable
    risk_level = Column(String, nullable=False)
    risk_score = Column(Float, nullable=False)
    secondary_json = Column(Text, nullable=True)  # backend/behavior/extended_rules.py::SecondaryBehaviors.as_dict() — raising_hand/standing/using_mobile_phone/etc, independent non-mutually-exclusive dimensions, additive-only, never affects the primary `behavior` field above

    @property
    def secondary(self) -> dict:
        """Parsed view of secondary_json for API consumption (backend/api/
        schemas.py::StateSnapshotOut) — read-only, never raises on
        malformed/missing JSON, matches the same pattern used by
        Track.behavior_counts / RiskEvent.reasons elsewhere in this file."""
        if not self.secondary_json:
            return {}
        try:
            import json
            parsed = json.loads(self.secondary_json)
            return parsed if isinstance(parsed, dict) else {}
        except (ValueError, TypeError):
            return {}


class RiskEvent(Base):
    __tablename__ = "risk_events"
    id = Column(String, primary_key=True, default=_uuid)
    session_id = Column(String, ForeignKey("sessions.id"), nullable=False)
    track_id = Column(String, ForeignKey("tracks.id"), nullable=False)

    start_video_ts = Column(Float, nullable=False)
    end_video_ts = Column(Float, nullable=False)
    risk_level = Column(String, nullable=False)  # LOW|MEDIUM|HIGH|CRITICAL|UNCERTAIN
    peak_score = Column(Float, nullable=False)

    ai_reasons_json = Column(Text, nullable=False)  # JSON list, immutable AI explanation
    rag_explanation = Column(Text, nullable=True)  # LLM-grounded explanation, separately stored

    status = Column(String, default="OPEN")  # OPEN|CLOSED

    session = relationship("MonitoringSession", back_populates="events")
    track = relationship("Track", back_populates="events")
    evidence = relationship("Evidence", back_populates="event", uselist=False)
    review = relationship("TeacherReview", back_populates="event", uselist=False)

    @property
    def stable_track_id(self) -> str:
        """Public student ID; tolerate historical rows storing the external ID.

        New events use the actual Track primary key for referential integrity.
        No historical rows are rewritten by this compatibility accessor.
        """
        if self.track is not None and self.track.session_id == self.session_id:
            return self.track.track_label.removeprefix("Student-").removeprefix("Track-")
        return self.track_id

    @property
    def reasons(self) -> list:
        """Parsed view of ai_reasons_json for API/dashboard consumption
        (backend/api/schemas.py::RiskEventOut). Read-only — does not alter
        the stored column, and never raises on malformed/missing JSON."""
        if not self.ai_reasons_json:
            return []
        try:
            import json
            parsed = json.loads(self.ai_reasons_json)
            return parsed if isinstance(parsed, list) else [str(parsed)]
        except (ValueError, TypeError):
            return []

    @property
    def has_evidence(self) -> bool:
        """True only when a real evidence snapshot was actually captured and
        saved to disk for this event (backend/services/evidence_capture.py).
        Never true just because the Evidence row exists — clip_status/
        snapshot_path must be genuinely populated."""
        return self.evidence is not None and bool(self.evidence.snapshot_path)


class Evidence(Base):
    __tablename__ = "evidence"
    id = Column(String, primary_key=True, default=_uuid)
    event_id = Column(String, ForeignKey("risk_events.id"), nullable=False)
    clip_path = Column(String, nullable=True)
    clip_status = Column(String, default="PENDING")  # PENDING|READY|FAILED
    snapshot_path = Column(String, nullable=True)
    detected_objects_json = Column(Text, nullable=True)
    pose_evidence_json = Column(Text, nullable=True)
    created_at = Column(DateTime, default=dt.datetime.utcnow)

    event = relationship("RiskEvent", back_populates="evidence")


class TeacherReview(Base):
    """Teacher's decision — stored separately, never overwrites the AI event (spec §44)."""
    __tablename__ = "teacher_reviews"
    id = Column(String, primary_key=True, default=_uuid)
    event_id = Column(String, ForeignKey("risk_events.id"), nullable=False)
    reviewer_id = Column(String, ForeignKey("users.id"), nullable=False)
    decision = Column(String, nullable=False)  # CONFIRMED_CHEATING|SUSPICIOUS_FURTHER_REVIEW|DISMISSED_FALSE_ALARM
    reason = Column(Text, nullable=True)
    reviewed_at = Column(DateTime, default=dt.datetime.utcnow)

    event = relationship("RiskEvent", back_populates="review")


class AuditLog(Base):
    __tablename__ = "audit_logs"
    id = Column(String, primary_key=True, default=_uuid)
    session_id = Column(String, ForeignKey("sessions.id"), nullable=True)
    event_id = Column(String, nullable=True)
    actor_id = Column(String, nullable=True)
    action = Column(String, nullable=False)
    details_json = Column(Text, nullable=True)
    created_at = Column(DateTime, default=dt.datetime.utcnow)

    session = relationship("MonitoringSession", back_populates="audit_logs")


class RAGKnowledgeDocument(Base):
    __tablename__ = "rag_knowledge_documents"
    id = Column(String, primary_key=True, default=_uuid)
    source_id = Column(String, nullable=False, index=True)  # e.g. SRC-IUB-09
    title = Column(String, nullable=False)
    status = Column(String, nullable=False)  # AUTHORITATIVE|SOURCE_SCOPED|HISTORICAL|PROPOSED|UNKNOWN|CONFLICT
    scope = Column(String, nullable=True)
    url = Column(String, nullable=True)
    content = Column(Text, nullable=False)
    year = Column(Integer, nullable=True)


class ProjectProfile(Base):
    """Canonical editable project metadata shared by the developer UI and chatbot."""
    __tablename__ = "project_profiles"
    id = Column(String, primary_key=True, default="default")
    profile_json = Column(Text, nullable=False)
    updated_at = Column(DateTime, default=dt.datetime.utcnow, onupdate=dt.datetime.utcnow)
