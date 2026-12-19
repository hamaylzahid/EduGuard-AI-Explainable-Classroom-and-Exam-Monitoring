from __future__ import annotations

import datetime as dt
from typing import List, Optional, Literal

from pydantic import BaseModel, EmailStr, Field, AliasChoices, field_validator


class UserCreate(BaseModel):
    email: EmailStr
    password: str
    full_name: Optional[str] = None
    role: Literal["teacher", "developer", "admin"] = "teacher"
    access_code: Optional[str] = None  # needed to sign up as a developer (see DEVELOPER_SIGNUP_CODE)

    @field_validator("password")
    @classmethod
    def strong_enough(cls, value: str) -> str:
        if len(value) < 8 or len(value) > 128:
            raise ValueError("Password must be 8-128 characters long")
        if not any(c.isalpha() for c in value) or not any(c.isdigit() for c in value):
            raise ValueError("Password must contain at least one letter and one number")
        return value


class UserOut(BaseModel):
    id: str
    email: str
    full_name: Optional[str] = None
    role: str

    class Config:
        from_attributes = True


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"


class LoginRequest(BaseModel):
    email: EmailStr
    password: str


class ClassCreate(BaseModel):
    name: str
    course: Optional[str] = None
    room: Optional[str] = None
    student_count: Optional[int] = None


class ClassOut(BaseModel):
    id: str
    teacher_id: str
    name: str
    course: Optional[str] = None
    room: Optional[str] = None
    student_count: Optional[int] = None
    created_at: dt.datetime

    class Config:
        from_attributes = True


class SessionCreate(BaseModel):
    mode: str  # CLASSROOM_MODE | EXAM_MODE
    source_type: str  # UPLOADED_VIDEO | WEBCAM | RTSP
    session_name: Optional[str] = None
    source_reference: Optional[str] = None
    class_id: Optional[str] = None
    analysis_profile: Optional[str] = None  # fast_cpu | balanced_cpu | high_accuracy


class SessionOut(BaseModel):
    id: str
    teacher_id: str
    class_id: Optional[str] = None
    mode: str
    source_type: str
    session_name: Optional[str] = None
    status: str
    analysis_profile: Optional[str] = None
    started_at: dt.datetime
    ended_at: Optional[dt.datetime] = None

    class Config:
        from_attributes = True


class RiskEventOut(BaseModel):
    id: str
    session_id: str
    track_id: str = Field(validation_alias=AliasChoices("stable_track_id", "track_id"))
    start_video_ts: float
    end_video_ts: float
    risk_level: str
    peak_score: float
    status: str
    reasons: List[str] = []
    rag_explanation: Optional[str] = None
    has_evidence: bool = False

    class Config:
        from_attributes = True


class TrackOut(BaseModel):
    id: str
    track_label: str
    first_seen_video_ts: float
    last_seen_video_ts: float
    last_behavior: Optional[str] = None
    dominant_behavior: Optional[str] = None
    latest_risk_level: Optional[str] = None
    behavior_counts: dict = {}
    alert_count: int = 0
    role: str = "STUDENT"

    class Config:
        from_attributes = True


class SessionSummaryOut(BaseModel):
    session_id: str
    status: str
    frames_processed: int = 0
    student_count: int = 0
    event_count: int = 0
    duration_seconds: float = 0.0  # real, derived from max observed video-time across tracks — never wall-clock
    risk_counts: dict = {}  # {"LOW": n, "MEDIUM": n, "HIGH": n, "CRITICAL": n}
    behavior_distribution: dict = {}  # real, summed from Track.behavior_counts across all tracks
    # AI vs human-reviewed breakdown — see TeacherReview. Student-role
    # events only (a TEACHER/INVIGILATOR's events are excluded, matching
    # the rest of this schema's student-only scope).
    ai_flagged_count: int = 0  # events with no TeacherReview yet
    human_confirmed_count: int = 0  # decision == CONFIRMED_CHEATING
    human_dismissed_count: int = 0  # decision == DISMISSED_FALSE_ALARM
    human_further_review_count: int = 0  # decision == SUSPICIOUS_FURTHER_REVIEW


class StateSnapshotOut(BaseModel):
    video_ts: float
    behavior: str
    confidence: Optional[float] = None
    risk_level: str
    risk_score: float
    secondary: dict = {}

    class Config:
        from_attributes = True


class TrackTimelineOut(BaseModel):
    track_id: str
    track_label: str
    role: str
    first_seen_video_ts: float
    last_seen_video_ts: float
    snapshots: List[StateSnapshotOut] = []


class SessionTimelineDataOut(BaseModel):
    """Everything progressive replay needs, fetched ONCE after processing
    completes — the frontend then reconstructs "state at timestamp T" for
    any T purely by looking up already-computed values here. Zero further
    backend calls, zero re-inference, per the product requirement."""
    session_id: str
    duration_seconds: float = 0.0
    tracks: List[TrackTimelineOut] = []
    events: List[RiskEventOut] = []


class AlertListItemOut(BaseModel):
    event_id: str
    session_id: str
    session_started_at: dt.datetime
    session_name: Optional[str] = None
    video_name: str = ""
    mode: str
    track_id: str  # canonical stable student id — never a raw tracker id
    risk_level: str
    start_video_ts: float
    end_video_ts: float
    reasons: List[str] = []
    has_evidence: bool = False
    status: str


class TimelineSegmentOut(BaseModel):
    behavior: str
    start_ts: float
    end_ts: float


class SessionHistoryItemOut(BaseModel):
    id: str
    mode: str = "CLASSROOM_MODE"
    source_type: str = "UPLOADED_VIDEO"
    status: str = "COMPLETED"
    analysis_profile: Optional[str] = "balanced_cpu"
    started_at: Optional[dt.datetime] = None
    ended_at: Optional[dt.datetime] = None
    session_name: Optional[str] = None
    video_name: Optional[str] = ""
    duration_seconds: float = 0.0
    student_count: int = 0
    event_count: int = 0
    focused_count: int = 0  # students whose latest_risk_level is LOW
    suspicious_count: int = 0  # MEDIUM
    high_risk_count: int = 0  # HIGH or CRITICAL
    risk_score_percent: float = 0.0  # weighted real formula — see session_routes.py comment; never a fabricated/LLM score
    has_output_video: bool = False
    has_csv_report: bool = False

    class Config:
        from_attributes = True


class SessionHistoryPageOut(BaseModel):
    items: list[SessionHistoryItemOut] = []
    total: int = 0
    page: int = 1
    page_size: int = 20
    total_pages: int = 0

    # Compatibility for internal callers that previously received a bare list;
    # HTTP clients still receive the stable paginated object above.
    def __len__(self):
        return len(self.items)

    def __iter__(self):
        return iter(self.items)


class TeacherReviewCreate(BaseModel):
    decision: str  # CONFIRMED_CHEATING | SUSPICIOUS_FURTHER_REVIEW | DISMISSED_FALSE_ALARM
    reason: Optional[str] = None


class TeacherReviewOut(BaseModel):
    id: str
    event_id: str
    reviewer_id: str
    decision: str
    reason: Optional[str] = None
    reviewed_at: dt.datetime

    class Config:
        from_attributes = True


class HealthOut(BaseModel):
    status: str
    environment: str
    database_reachable: bool
    llm_providers_configured: List[str]
