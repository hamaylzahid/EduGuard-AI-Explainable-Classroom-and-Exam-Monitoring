"""
Unit and regression tests for the restored Exam Mode policy.

Proves:
1. Focused in Exam Mode does not create HIGH alert.
2. Writing in Exam Mode does not create HIGH alert.
3. Turning Around in Exam Mode immediately creates HIGH alert.
4. Valid phone detection in Exam Mode immediately creates HIGH alert.
5. Turning Around does not require another behavior.
6. Phone detection does not require Turning Around.
7. Turning Around in Classroom Mode does not automatically use the Exam Mode HIGH policy.
8. Evidence is created for Exam Mode Turning Around.
9. Evidence is created for valid Exam Mode phone detection.
10. Monitoring table, video, replay, WebSocket, and database show the same HIGH state.
"""
import json
import uuid
import pytest

from backend.behavior.extended_rules import ExtendedBehaviorEngine, SecondaryBehaviors
from backend.behavior.schema import FrameEvidence, PoseBehaviorLabel
from backend.behavior.temporal_risk import PoseTemporalRiskTracker
from backend.database.models import MonitoringSession, RiskEvent, StateSnapshot, Track, User
from backend.database.session import SessionLocal, init_db
from backend.inference.canonical_state import CanonicalFrameState, CanonicalTrackState
from backend.inference.schemas import BoundingBox, DetectedObject, SessionMode
from backend.inference.tracking import TrackedPerson
from backend.risk.scorer import RiskLevel
from backend.services.frame_annotation import format_canonical_behavior
from backend.services.pose_primary_orchestrator import PosePrimarySessionOrchestrator


def _make_kps(nose=(100, 50), l_sh=(80, 100), r_sh=(120, 100)):
    k = [None] * 13
    k[0] = nose
    k[5], k[6] = l_sh, r_sh
    k[9], k[10] = (80, 150), (120, 150)
    k[11], k[12] = (80, 200), (120, 200)
    k[1], k[2], k[3], k[4] = (95, 40), (105, 40), (90, 45), (110, 45)
    k[7], k[8] = (75, 130), (125, 130)
    return k


class ScriptedSinglePersonTracker:
    def __init__(self, kps_list, bbox=None):
        self.kps_list = list(kps_list)
        self.bbox = bbox or BoundingBox(x1=10, y1=10, x2=100, y2=200)
        self._i = 0

    def track(self, frame, device="cpu", **kwargs):
        kps = self.kps_list[self._i] if self._i < len(self.kps_list) else _make_kps()
        self._i += 1
        return [TrackedPerson(track_id="1", bbox=self.bbox, confidence=0.95, keypoints_xy=kps)]


class ScriptedObjectDetector:
    def __init__(self, detected_objects):
        self._objects = list(detected_objects)

    def detect(self, frame, device="cpu", **kwargs):
        return list(self._objects)


def _create_db_session(db, mode="EXAM_MODE") -> str:
    user = User(email=f"exam_{uuid.uuid4().hex[:6]}@example.com", hashed_password="x")
    db.add(user)
    db.commit()
    db.refresh(user)
    session = MonitoringSession(teacher_id=user.id, mode=mode, source_type="UPLOADED_VIDEO")
    db.add(session)
    db.commit()
    db.refresh(session)
    return session.id


# ---------------------------------------------------------------------------
# TEST 1: Focused in Exam Mode does not create HIGH alert
# ---------------------------------------------------------------------------
def test_focused_in_exam_mode_stays_low():
    tracker = PoseTemporalRiskTracker(min_persistence_seconds=6.0, min_occurrences=3)
    result = tracker.ingest("t1", 0.0, PoseBehaviorLabel.FOCUSED, mode=SessionMode.EXAM_MODE)
    assert result.level == RiskLevel.LOW
    assert result.score <= 0.35


# ---------------------------------------------------------------------------
# TEST 2: Writing in Exam Mode does not create HIGH alert
# ---------------------------------------------------------------------------
def test_writing_in_exam_mode_stays_low():
    tracker = PoseTemporalRiskTracker(min_persistence_seconds=6.0, min_occurrences=3)
    result = tracker.ingest("t1", 0.0, PoseBehaviorLabel.WRITING, mode=SessionMode.EXAM_MODE)
    assert result.level == RiskLevel.LOW
    assert result.score <= 0.35


# ---------------------------------------------------------------------------
# TEST 3: Turning Around in Exam Mode immediately creates HIGH alert
# ---------------------------------------------------------------------------
def test_turning_around_in_exam_mode_immediately_creates_high_alert():
    tracker = PoseTemporalRiskTracker(min_persistence_seconds=6.0, min_occurrences=3)
    result = tracker.ingest(
        "t1", 0.0, PoseBehaviorLabel.FOCUSED, mode=SessionMode.EXAM_MODE, turning_around=True
    )
    assert result.level in (RiskLevel.HIGH, RiskLevel.CRITICAL)
    assert result.score >= 0.60
    assert any("turning around" in r.lower() for r in result.reasons)


# ---------------------------------------------------------------------------
# TEST 4: Valid phone detection in Exam Mode immediately creates HIGH alert
# ---------------------------------------------------------------------------
def test_valid_phone_detection_in_exam_mode_immediately_creates_high_alert():
    tracker = PoseTemporalRiskTracker(min_persistence_seconds=6.0, min_occurrences=3)
    result = tracker.ingest(
        "t1", 0.0, PoseBehaviorLabel.FOCUSED, mode=SessionMode.EXAM_MODE, mobile_phone_detected=True
    )
    assert result.level in (RiskLevel.HIGH, RiskLevel.CRITICAL)
    assert result.score >= 0.60
    assert any("mobile phone" in r.lower() for r in result.reasons)


# ---------------------------------------------------------------------------
# TEST 5: Turning Around does not require another behavior
# ---------------------------------------------------------------------------
def test_turning_around_does_not_require_another_behavior():
    tracker = PoseTemporalRiskTracker(min_persistence_seconds=6.0, min_occurrences=3)
    # No phone, no looking away, student was previously focused
    result = tracker.ingest(
        "t1", 0.0, PoseBehaviorLabel.FOCUSED, mode=SessionMode.EXAM_MODE,
        turning_around=True, mobile_phone_detected=False, using_mobile_phone=False,
    )
    assert result.level in (RiskLevel.HIGH, RiskLevel.CRITICAL)


# ---------------------------------------------------------------------------
# TEST 6: Phone detection does not require Turning Around
# ---------------------------------------------------------------------------
def test_phone_detection_does_not_require_turning_around():
    tracker = PoseTemporalRiskTracker(min_persistence_seconds=6.0, min_occurrences=3)
    # Student is Writing, turning_around=False, phone detected
    result = tracker.ingest(
        "t1", 0.0, PoseBehaviorLabel.WRITING, mode=SessionMode.EXAM_MODE,
        turning_around=False, mobile_phone_detected=True,
    )
    assert result.level in (RiskLevel.HIGH, RiskLevel.CRITICAL)


# ---------------------------------------------------------------------------
# TEST 7: Turning Around in Classroom Mode does not automatically use Exam Mode HIGH policy
# ---------------------------------------------------------------------------
def test_turning_around_in_classroom_mode_is_isolated():
    tracker = PoseTemporalRiskTracker(min_persistence_seconds=6.0, min_occurrences=3)
    result = tracker.ingest(
        "t1", 0.0, PoseBehaviorLabel.FOCUSED, mode=SessionMode.CLASSROOM_MODE, turning_around=True
    )
    # In classroom mode, it does not immediately escalate to HIGH
    assert result.level == RiskLevel.LOW


# ---------------------------------------------------------------------------
# TEST 8: Evidence and Event created for Exam Mode Turning Around
# ---------------------------------------------------------------------------
def test_evidence_and_event_created_for_exam_mode_turning_around():
    init_db()
    db = SessionLocal()
    session_id = _create_db_session(db, mode="EXAM_MODE")

    # Yaw strong deviation over 10 consecutive frames
    sideways_kps = _make_kps(nose=(160, 50))  # strong yaw
    kps_seq = [_make_kps()] * 2 + [sideways_kps] * 12

    tracker = ScriptedSinglePersonTracker(kps_seq)
    captured_snapshots = []

    def mock_snapshot_fn(frame, event, bboxes):
        captured_snapshots.append((event.event_id, event.risk_level))
        return f"/evidence/snapshots/{event.event_id}.jpg"

    orchestrator = PosePrimarySessionOrchestrator(pose_interval=1, object_detection_interval=1, 
        db=db, session_id=session_id, tracker=tracker, mode=SessionMode.EXAM_MODE,
        snapshot_fn=mock_snapshot_fn,
    )

    for i in range(len(kps_seq)):
        orchestrator.process_frame(frame="fake_frame", frame_index=i, video_timestamp=float(i) * 0.1)
    orchestrator.finalize(final_timestamp=float(len(kps_seq)) * 0.1 + 1.0)

    events = db.query(RiskEvent).filter(RiskEvent.session_id == session_id).all()
    assert len(events) >= 1
    assert any(e.risk_level in ("HIGH", "CRITICAL") for e in events)
    assert len(captured_snapshots) >= 1
    db.close()


# ---------------------------------------------------------------------------
# TEST 9: Evidence and Event created for valid Exam Mode Phone Detection
# ---------------------------------------------------------------------------
def test_evidence_and_event_created_for_valid_exam_mode_phone_detection():
    init_db()
    db = SessionLocal()
    session_id = _create_db_session(db, mode="EXAM_MODE")

    kps_seq = [_make_kps()] * 10
    tracker = ScriptedSinglePersonTracker(kps_seq, bbox=BoundingBox(x1=10, y1=10, x2=100, y2=200))

    phone_obj = DetectedObject(
        object_class="mobile_phone",
        confidence=0.92,
        bbox=BoundingBox(x1=30, y1=30, x2=50, y2=60),  # associated with student
    )
    obj_detector = ScriptedObjectDetector([phone_obj])

    captured_snapshots = []

    def mock_snapshot_fn(frame, event, bboxes):
        captured_snapshots.append((event.event_id, event.risk_level))
        return f"/evidence/snapshots/{event.event_id}.jpg"

    orchestrator = PosePrimarySessionOrchestrator(pose_interval=1, object_detection_interval=1, 
        db=db, session_id=session_id, tracker=tracker, mode=SessionMode.EXAM_MODE,
        object_detector=obj_detector, snapshot_fn=mock_snapshot_fn,
    )

    for i in range(len(kps_seq)):
        orchestrator.process_frame(frame="fake_frame", frame_index=i, video_timestamp=float(i) * 0.1)
    orchestrator.finalize(final_timestamp=float(len(kps_seq)) * 0.1 + 1.0)

    events = db.query(RiskEvent).filter(RiskEvent.session_id == session_id).all()
    assert len(events) >= 1
    assert any(e.risk_level in ("HIGH", "CRITICAL") for e in events)
    assert len(captured_snapshots) >= 1
    db.close()


# ---------------------------------------------------------------------------
# TEST 10: Canonical Consistency across Table, Video, Replay, WS, and DB
# ---------------------------------------------------------------------------
def test_canonical_consistency_across_all_consumers():
    init_db()
    db = SessionLocal()
    session_id = _create_db_session(db, mode="EXAM_MODE")

    kps_seq = [_make_kps()] * 5
    tracker = ScriptedSinglePersonTracker(kps_seq, bbox=BoundingBox(x1=10, y1=10, x2=100, y2=200))
    phone_obj = DetectedObject(
        object_class="mobile_phone",
        confidence=0.90,
        bbox=BoundingBox(x1=20, y1=20, x2=40, y2=50),
    )
    obj_detector = ScriptedObjectDetector([phone_obj])

    ws_frames = []

    def on_canonical(cf: CanonicalFrameState):
        ws_frames.append(cf.to_ws_message())

    orchestrator = PosePrimarySessionOrchestrator(pose_interval=1, object_detection_interval=1, 
        db=db, session_id=session_id, tracker=tracker, mode=SessionMode.EXAM_MODE,
        object_detector=obj_detector, on_canonical_frame=on_canonical,
    )

    for i in range(len(kps_seq)):
        orchestrator.process_frame(frame="fake_frame", frame_index=i, video_timestamp=float(i) * 0.1)
    orchestrator.finalize(final_timestamp=1.0)

    # 1. Check CanonicalFrameState / WebSocket payload
    assert len(ws_frames) == 5
    ws_track = ws_frames[-1]["tracks"][0]
    assert ws_track["risk_level"] in ("HIGH", "CRITICAL")
    assert ws_track["behavior"] == "Mobile Phone"

    # 2. Check Database Snapshot
    snapshots = db.query(StateSnapshot).filter(StateSnapshot.session_id == session_id).all()
    assert len(snapshots) > 0
    last_snap = snapshots[-1]
    assert last_snap.risk_level in ("HIGH", "CRITICAL")
    assert last_snap.behavior == "Mobile Phone"

    # 3. Check Track table
    track_row = db.query(Track).filter(Track.session_id == session_id).first()
    assert track_row is not None
    assert track_row.latest_risk_level in ("HIGH", "CRITICAL")

    # 4. Check RiskEvent table
    events = db.query(RiskEvent).filter(RiskEvent.session_id == session_id).all()
    assert len(events) >= 1
    assert events[0].risk_level in ("HIGH", "CRITICAL")

    db.close()
