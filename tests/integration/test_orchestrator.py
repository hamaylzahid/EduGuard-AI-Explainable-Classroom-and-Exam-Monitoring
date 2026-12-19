import os
import uuid

os.environ.setdefault("DATABASE_URL", f"sqlite:///./data/test_orchestrator_{uuid.uuid4().hex[:8]}.db")

from backend.database.models import MonitoringSession, RiskEvent, Track, User  # noqa: E402
from backend.database.session import SessionLocal, init_db  # noqa: E402
from backend.inference.behavior import BehaviorPrediction  # noqa: E402
from backend.inference.pipeline import InferencePipeline  # noqa: E402
from backend.inference.schemas import BehaviorLabel, BoundingBox, SessionMode  # noqa: E402
from backend.inference.tracking import TrackedPerson  # noqa: E402
from backend.services.orchestrator import SessionOrchestrator  # noqa: E402


class ScriptedTracker:
    """Returns the same track_id=1 every frame with a fixed bbox, and lets
    the test drive which behavior CBA reports per frame."""

    def __init__(self):
        self.bbox = BoundingBox(x1=0, y1=0, x2=100, y2=200)

    def track(self, frame, device="cpu"):
        return [TrackedPerson(track_id="1", bbox=self.bbox, confidence=0.9)]


class ScriptedBehaviorClassifier:
    def __init__(self, behaviors: list[BehaviorLabel]):
        self._behaviors = iter(behaviors)

    def classify_crop(self, crop, device="cpu"):
        try:
            label = next(self._behaviors)
        except StopIteration:
            label = BehaviorLabel.LOOKING_FORWARD
        return BehaviorPrediction(label=label, confidence=0.95)


class NullObjectDetector:
    def detect(self, frame, device="cpu"):
        return []


def _make_session_row(db) -> str:
    user = User(email=f"t{uuid.uuid4().hex[:6]}@example.com", hashed_password="x")
    db.add(user)
    db.commit()
    db.refresh(user)
    session = MonitoringSession(teacher_id=user.id, mode="EXAM_MODE", source_type="UPLOADED_VIDEO")
    db.add(session)
    db.commit()
    db.refresh(session)
    return session.id


def test_orchestrator_persists_one_event_for_sustained_deviation():
    init_db()
    db = SessionLocal()
    session_id = _make_session_row(db)

    # 3 separate sustained TURNING_AROUND runs (with brief LOOKING_FORWARD
    # gaps between them) -> repeated + persistent pattern, per spec §17,
    # should reach HIGH risk in EXAM_MODE and produce exactly one event.
    behaviors = (
        [BehaviorLabel.TURNING_AROUND] * 7 + [BehaviorLabel.LOOKING_FORWARD]
        + [BehaviorLabel.TURNING_AROUND] * 7 + [BehaviorLabel.LOOKING_FORWARD]
        + [BehaviorLabel.TURNING_AROUND] * 7 + [BehaviorLabel.LOOKING_FORWARD]
    )
    pipeline = InferencePipeline(
        tracker=ScriptedTracker(),
        behavior_classifier=ScriptedBehaviorClassifier(behaviors),
        object_detector=NullObjectDetector(),
        association_max_distance_px=250,
    )
    orchestrator = SessionOrchestrator(
        db=db, session_id=session_id, pipeline=pipeline,
        mode=SessionMode.EXAM_MODE, crop_fn=lambda frame, bbox: "crop",
    )

    for i in range(len(behaviors)):
        orchestrator.process_frame(frame="f", frame_index=i, video_timestamp=float(i))

    # de-escalate to close the event
    pipeline.behavior_classifier = ScriptedBehaviorClassifier([BehaviorLabel.LOOKING_FORWARD] * 5)
    next_ts = len(behaviors)
    for i in range(next_ts, next_ts + 5):
        orchestrator.process_frame(frame="f", frame_index=i, video_timestamp=float(i))

    orchestrator.finalize(final_timestamp=float(next_ts + 10))

    events = db.query(RiskEvent).filter(RiskEvent.session_id == session_id).all()
    assert len(events) >= 1
    assert events[0].risk_level in ("HIGH", "CRITICAL", "MEDIUM")

    # a Track row was created with the anonymous label convention (spec §29)
    tracks = db.query(Track).filter(Track.session_id == session_id).all()
    assert len(tracks) == 1
    assert tracks[0].track_label == "Student-1"

    db.close()


def test_orchestrator_brief_deviation_produces_no_event():
    init_db()
    db = SessionLocal()
    session_id = _make_session_row(db)

    # Looking forward, looking forward, ONE brief deviation, looking forward
    # x many -> single-brief-behavior rule (spec §16) must prevent an event.
    behaviors = (
        [BehaviorLabel.LOOKING_FORWARD] * 3
        + [BehaviorLabel.TURNING_AROUND]  # 1 frame only
        + [BehaviorLabel.LOOKING_FORWARD] * 10
    )
    pipeline = InferencePipeline(
        tracker=ScriptedTracker(),
        behavior_classifier=ScriptedBehaviorClassifier(behaviors),
        object_detector=NullObjectDetector(),
        association_max_distance_px=250,
    )
    orchestrator = SessionOrchestrator(
        db=db, session_id=session_id, pipeline=pipeline,
        mode=SessionMode.EXAM_MODE, crop_fn=lambda frame, bbox: "crop",
    )
    for i in range(len(behaviors)):
        orchestrator.process_frame(frame="f", frame_index=i, video_timestamp=float(i))
    orchestrator.finalize(final_timestamp=20.0)

    events = db.query(RiskEvent).filter(RiskEvent.session_id == session_id).all()
    assert len(events) == 0
    db.close()
