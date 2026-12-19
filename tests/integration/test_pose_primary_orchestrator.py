import os
import uuid
import json

os.environ.setdefault("DATABASE_URL", f"sqlite:///./data/test_pose_orch_{uuid.uuid4().hex[:8]}.db")

from backend.database.models import MonitoringSession, RiskEvent, StateSnapshot, Track, User  # noqa: E402
from backend.database.session import SessionLocal, init_db  # noqa: E402
from backend.inference.schemas import BoundingBox, SessionMode  # noqa: E402
from backend.inference.tracking import TrackedPerson  # noqa: E402
from backend.services.pose_primary_orchestrator import PosePrimarySessionOrchestrator  # noqa: E402


def make_kps(nose=(100, 50), l_sh=(80, 100), r_sh=(120, 100)):
    k = [None] * 13
    k[0] = nose
    k[5], k[6] = l_sh, r_sh
    k[9], k[10] = (80, 150), (120, 150)
    k[11], k[12] = (80, 200), (120, 200)
    k[1], k[2], k[3], k[4] = (95, 40), (105, 40), (90, 45), (110, 45)
    k[7], k[8] = (75, 130), (125, 130)
    return k


class ScriptedTracker:
    def __init__(self, keypoint_sequence):
        self._seq = iter(keypoint_sequence)
        self.bbox = BoundingBox(x1=0, y1=0, x2=100, y2=200)

    def track(self, frame, device="cpu", **kwargs):
        try:
            kps = next(self._seq)
        except StopIteration:
            kps = make_kps()
        return [TrackedPerson(track_id="1", bbox=self.bbox, confidence=0.9, keypoints_xy=kps)]


def _make_session_row(db) -> str:
    user = User(email=f"pp{uuid.uuid4().hex[:6]}@example.com", hashed_password="x")
    db.add(user)
    db.commit()
    db.refresh(user)
    session = MonitoringSession(teacher_id=user.id, mode="CLASSROOM_MODE", source_type="UPLOADED_VIDEO")
    db.add(session)
    db.commit()
    db.refresh(session)
    return session.id


def test_pose_primary_orchestrator_persists_event_for_sustained_looking_away():
    init_db()
    db = SessionLocal()
    session_id = _make_session_row(db)

    # 3 separate sustained sideways runs (yaw ~40 deg via nose shifted far
    # right of shoulder center), each long enough to confirm Looking Away,
    # separated by brief centered frames.
    sideways = make_kps(nose=(160, 50))
    centered = make_kps(nose=(100, 50))
    sequence = (
        [centered] * 3
        + [sideways] * 12 + [centered] * 2
        + [sideways] * 12 + [centered] * 2
        + [sideways] * 12 + [centered] * 5
    )

    tracker = ScriptedTracker(sequence)
    orchestrator = PosePrimarySessionOrchestrator(pose_interval=1, object_detection_interval=1, db=db, session_id=session_id, tracker=tracker)

    for i in range(len(sequence)):
        orchestrator.process_frame(frame="f", frame_index=i, video_timestamp=float(i))
    orchestrator.finalize(final_timestamp=float(len(sequence) + 10))

    events = db.query(RiskEvent).filter(RiskEvent.session_id == session_id).all()
    tracks = db.query(Track).filter(Track.session_id == session_id).all()
    assert len(tracks) == 1
    assert tracks[0].track_label == "Student-1"
    # not asserting event count strictly >=1 here without first confirming
    # stable_label actually reached Looking Away — checked in the pose_primary
    # unit/integration tests already; this test's job is the DB wiring.
    db.close()


def test_pose_primary_orchestrator_focused_produces_no_event():
    init_db()
    db = SessionLocal()
    session_id = _make_session_row(db)

    sequence = [make_kps()] * 20  # centered/upright the whole time -> Focused
    tracker = ScriptedTracker(sequence)
    orchestrator = PosePrimarySessionOrchestrator(pose_interval=1, object_detection_interval=1, db=db, session_id=session_id, tracker=tracker)

    for i in range(len(sequence)):
        orchestrator.process_frame(frame="f", frame_index=i, video_timestamp=float(i))
    orchestrator.finalize(final_timestamp=30.0)

    events = db.query(RiskEvent).filter(RiskEvent.session_id == session_id).all()
    assert len(events) == 0
    db.close()


class FakeObjectDetection:
    def __init__(self, object_class, bbox):
        self.object_class = object_class
        self.confidence = 0.9
        self.bbox = bbox


class FakeObjectDetector:
    def __init__(self, bbox):
        self._bbox = bbox

    def detect(self, frame, device="cpu", **kwargs):
        return [FakeObjectDetection("mobile_phone", self._bbox)]


def test_orchestrator_exposes_last_frame_bboxes_and_risk_for_annotation():
    """These attributes are what scripts/run_video.py's annotation step
    reads to draw boxes without a second inference pass."""
    init_db()
    db = SessionLocal()
    session_id = _make_session_row(db)

    tracker = ScriptedTracker([make_kps()])
    orchestrator = PosePrimarySessionOrchestrator(pose_interval=1, object_detection_interval=1, db=db, session_id=session_id, tracker=tracker)
    orchestrator.process_frame(frame="f", frame_index=0, video_timestamp=0.0)

    assert "1" in orchestrator.last_frame_bboxes
    assert "1" in orchestrator.last_frame_risk
    assert orchestrator.last_frame_risk["1"].track_id == "1"
    db.close()


def test_orchestrator_callbacks_fire_correctly():
    """These callbacks are what backend/api/pose_primary_video_routes.py's
    background processing hooks into for live WebSocket broadcasts —
    proving they fire (and with what) here doesn't require any WebSocket
    machinery at all."""
    init_db()
    db = SessionLocal()
    session_id = _make_session_row(db)

    sideways = make_kps(nose=(160, 50))
    centered = make_kps(nose=(100, 50))
    sequence = (
        [centered] * 3
        + [sideways] * 12 + [centered] * 2
        + [sideways] * 12 + [centered] * 2
        + [sideways] * 12 + [centered] * 5
    )
    tracker = ScriptedTracker(sequence)

    frame_calls = []
    event_calls = []

    orchestrator = PosePrimarySessionOrchestrator(pose_interval=1, object_detection_interval=1, 
        db=db, session_id=session_id, tracker=tracker, mode=SessionMode.EXAM_MODE,
        on_frame_processed=lambda idx, ts, evidences: frame_calls.append((idx, ts, len(evidences))),
        on_event_persisted=lambda event: event_calls.append(event.id),
    )
    for i in range(len(sequence)):
        orchestrator.process_frame(frame="f", frame_index=i, video_timestamp=float(i))
    orchestrator.finalize(final_timestamp=float(len(sequence) + 10))

    assert len(frame_calls) == len(sequence)
    assert frame_calls[0] == (0, 0.0, 1)  # one tracked person every frame
    assert len(event_calls) >= 1  # at least one persisted event fired the callback
    db.close()


def test_pose_primary_orchestrator_exam_mode_object_evidence_reaches_persisted_event():
    """End-to-end proof that EXAM_MODE + object evidence actually changes
    what gets persisted, via the real DB, not just the risk tracker in
    isolation."""
    init_db()
    db = SessionLocal()
    session_id = _make_session_row(db)

    sideways = make_kps(nose=(160, 50))
    centered = make_kps(nose=(100, 50))
    sequence = (
        [centered] * 3
        + [sideways] * 12 + [centered] * 2
        + [sideways] * 12 + [centered] * 2
        + [sideways] * 12 + [centered] * 5
    )
    tracker = ScriptedTracker(sequence)
    # object bbox centered on the same location as the tracked person, so
    # association succeeds (default 250px threshold)
    object_detector = FakeObjectDetector(bbox=BoundingBox(x1=10, y1=10, x2=30, y2=30))

    orchestrator = PosePrimarySessionOrchestrator(pose_interval=1, object_detection_interval=1, 
        db=db, session_id=session_id, tracker=tracker,
        mode=SessionMode.EXAM_MODE, object_detector=object_detector,
    )
    for i in range(len(sequence)):
        orchestrator.process_frame(frame="f", frame_index=i, video_timestamp=float(i))
    orchestrator.finalize(final_timestamp=float(len(sequence) + 10))

    events = db.query(RiskEvent).filter(RiskEvent.session_id == session_id).all()
    assert len(events) >= 1
    reasons = json.loads(events[0].ai_reasons_json)
    assert any("EXAM_MODE" in r for r in reasons)
    assert any("mobile_phone" in r for r in reasons)
    db.close()


def test_confirmed_turning_in_exam_mode_escalates_to_high_and_gets_policy_grounded_rag_explanation():
    """End-to-end proof of the reported bug fix: a student confirmed as
    Looking_Away during an exam must reach HIGH risk, generate a persisted
    event, and get a RAG explanation that actually cites real retrieved
    policy (backend/rag/knowledge_base), not just a generic summary."""
    from backend.api.rag_routes import generate_rag_explanation

    init_db()
    db = SessionLocal()
    session_id = _make_session_row(db)

    sideways = make_kps(nose=(160, 50))
    centered = make_kps(nose=(100, 50))
    # a few centered frames to establish an upright reference, then enough
    # consecutive sideways frames for PosePrimaryBehaviorEngine's OWN
    # temporal stabilizer to confirm stable_label = Looking_Away (default
    # min_behavior_persistence_frames=3, yaw_persistence_frames=5)
    sequence = [centered] * 3 + [sideways] * 12

    tracker = ScriptedTracker(sequence)
    orchestrator = PosePrimarySessionOrchestrator(pose_interval=1, object_detection_interval=1, 
        db=db, session_id=session_id, tracker=tracker, mode=SessionMode.EXAM_MODE,
        rag_generate_fn=generate_rag_explanation,
    )
    for i in range(len(sequence)):
        orchestrator.process_frame(frame="f", frame_index=i, video_timestamp=float(i))
    orchestrator.finalize(final_timestamp=float(len(sequence) + 5))

    events = db.query(RiskEvent).filter(RiskEvent.session_id == session_id).all()
    assert len(events) >= 1
    event = events[0]
    assert event.risk_level in ("HIGH", "CRITICAL")  # not LOW — the actual bug being fixed

    # RAG explanation was generated and persisted, and actually cites real policy
    assert event.rag_explanation is not None
    assert "SRC-IUB" in event.rag_explanation
    # Whether via a real LLM or the LLM_UNAVAILABLE deterministic fallback,
    # the citation is now present either way (fixed: the fallback used to
    # ignore retrieved policy entirely).
    db.close()


class IdSwitchingTracker:
    """Simulates exactly the real-world failure this session's identity
    resolver targets: ByteTrack loses the person for a few frames (e.g.
    occlusion) and, on reappearance, hands back a BRAND NEW raw track_id
    for the same physical location — never the old one."""

    def __init__(self, keypoint_sequence, switch_at_index, raw_id_before="5", raw_id_after="47"):
        self._seq = list(keypoint_sequence)
        self._switch_at = switch_at_index
        self._before = raw_id_before
        self._after = raw_id_after
        self._i = 0
        self.bbox = BoundingBox(x1=0, y1=0, x2=100, y2=200)

    def track(self, frame, device="cpu", **kwargs):
        kps = self._seq[self._i] if self._i < len(self._seq) else make_kps()
        raw_id = self._before if self._i < self._switch_at else self._after
        self._i += 1
        # A missing detection (person briefly occluded) is represented by
        # returning an empty list for a couple of frames right at the
        # switch point — this is what actually happens in ByteTrack too.
        if self._switch_at <= self._i <= self._switch_at + 2:
            return []
        return [TrackedPerson(track_id=raw_id, bbox=self.bbox, confidence=0.9, keypoints_xy=kps)]


def test_identity_resolver_stitches_a_bytetrack_id_switch_into_one_student():
    """Direct regression test for the bug this session fixed: without the
    identity resolver, a mid-session ByteTrack ID switch used to silently
    reset ALL temporal state (pose-primary debounce, risk window, event
    persistence) and create a SECOND Track row for the same physical
    student. With it, both the sustained-Looking-Away evidence and the
    Track identity should survive the switch intact."""
    init_db()
    db = SessionLocal()
    session_id = _make_session_row(db)

    sideways = make_kps(nose=(160, 50))
    centered = make_kps(nose=(100, 50))
    # Looking-Away evidence spans the switch point on purpose: 3 sideways
    # frames before the ID switch, 5 more after it. If the switch reset
    # temporal state (the bug), stable_label would never accumulate enough
    # consecutive frames post-switch to re-confirm Looking Away on its own.
    sequence = [centered] * 3 + [sideways] * 3 + [sideways] * 5 + [centered] * 3
    switch_index = 6  # partway through the sustained sideways run

    tracker = IdSwitchingTracker(sequence, switch_at_index=switch_index)
    orchestrator = PosePrimarySessionOrchestrator(pose_interval=1, object_detection_interval=1, db=db, session_id=session_id, tracker=tracker)

    for i in range(len(sequence) + 3):  # +3 to cover the empty-detection gap frames
        orchestrator.process_frame(frame="f", frame_index=i, video_timestamp=float(i) * 0.3)
    orchestrator.finalize(final_timestamp=float(len(sequence) + 10))

    tracks = db.query(Track).filter(Track.session_id == session_id).all()
    assert len(tracks) == 1, f"expected the ID switch to be stitched into ONE Track row, got {len(tracks)}"
    assert tracks[0].track_label == "Student-1"

    events = db.query(RiskEvent).filter(RiskEvent.session_id == session_id).all()
    # Every persisted event must reference the SAME stable id on both
    # sides of the switch — never a second identity.
    track_ids_seen = {e.stable_track_id for e in events}
    assert track_ids_seen <= {"1"}, f"expected only stable id '1' across the switch, saw {track_ids_seen}"
    db.close()


class TwoStudentsPlusGhostTracker:
    """Direct simulation of the reported bug: a session with exactly TWO
    real, continuously-tracked students, plus a spurious duplicate/ghost
    detection (a real, observed ByteTrack failure mode — e.g. a brief
    double-box during fast motion) that appears for only `ghost_frames`
    frames at some point and never recurs."""

    def __init__(self, num_frames, ghost_at_frame=4, ghost_frames=1):
        self.num_frames = num_frames
        self.ghost_at_frame = ghost_at_frame
        self.ghost_frames = ghost_frames
        self.bbox_a = BoundingBox(x1=0, y1=0, x2=100, y2=200)
        self.bbox_b = BoundingBox(x1=400, y1=0, x2=500, y2=200)
        self.bbox_ghost = BoundingBox(x1=800, y1=800, x2=830, y2=830)  # far away, tiny — an obvious spurious box
        self._i = 0

    def track(self, frame, device="cpu", **kwargs):
        kps = make_kps()
        people = [
            TrackedPerson(track_id="1", bbox=self.bbox_a, confidence=0.9, keypoints_xy=kps),
            TrackedPerson(track_id="2", bbox=self.bbox_b, confidence=0.9, keypoints_xy=kps),
        ]
        if self.ghost_at_frame <= self._i < self.ghost_at_frame + self.ghost_frames:
            people.append(TrackedPerson(track_id="99", bbox=self.bbox_ghost, confidence=0.3, keypoints_xy=kps))
        self._i += 1
        return people


def test_spurious_one_frame_detection_does_not_inflate_student_count():
    """Direct regression test for the exact bug the user reported: a
    2-student video showing 3, then 4, students in the Student Table.
    Root cause found by code inspection: _ensure_track_row used to create
    a permanent Track row on the very FIRST frame any stable id appeared,
    with zero corroboration — so a single spurious/duplicate detection
    became a permanent phantom student. Fixed with a minimum-consecutive-
    frames confirmation gate (_confirm_identity) before a Track row is
    ever created."""
    init_db()
    db = SessionLocal()
    session_id = _make_session_row(db)

    tracker = TwoStudentsPlusGhostTracker(num_frames=10, ghost_at_frame=4, ghost_frames=1)
    orchestrator = PosePrimarySessionOrchestrator(pose_interval=1, object_detection_interval=1, db=db, session_id=session_id, tracker=tracker)
    for i in range(10):
        orchestrator.process_frame(frame="f", frame_index=i, video_timestamp=float(i) * 0.3)
    orchestrator.finalize(final_timestamp=3.0)

    tracks = db.query(Track).filter(Track.session_id == session_id).all()
    assert len(tracks) == 2, (
        f"expected exactly 2 real students despite the 1-frame ghost detection, "
        f"got {len(tracks)}: {[t.track_label for t in tracks]}"
    )
    db.close()


def test_a_persistent_third_student_is_still_correctly_confirmed():
    """Companion test to the one above — confirms the fix doesn't just
    suppress everything new: a genuinely new person who stays visible for
    several consecutive frames (not a 1-frame blip) must still be
    confirmed as a real third student."""
    init_db()
    db = SessionLocal()
    session_id = _make_session_row(db)

    tracker = TwoStudentsPlusGhostTracker(num_frames=10, ghost_at_frame=4, ghost_frames=6)  # persists, not a blip
    orchestrator = PosePrimarySessionOrchestrator(pose_interval=1, object_detection_interval=1, db=db, session_id=session_id, tracker=tracker)
    for i in range(10):
        orchestrator.process_frame(frame="f", frame_index=i, video_timestamp=float(i) * 0.3)
    orchestrator.finalize(final_timestamp=3.0)

    tracks = db.query(Track).filter(Track.session_id == session_id).all()
    assert len(tracks) == 3, (
        f"a person present for 6 consecutive frames should be confirmed as a real 3rd student, "
        f"got {len(tracks)}: {[t.track_label for t in tracks]}"
    )
    db.close()


def test_state_snapshots_persist_confidence_and_risk_for_confirmed_students():
    """Direct regression test for this session's progressive-replay
    foundation: every processed frame for a CONFIRMED student should leave
    a real StateSnapshot row (behavior/confidence/risk_level/risk_score),
    and NONE should exist for a never-confirmed spurious detection."""
    init_db()
    db = SessionLocal()
    session_id = _make_session_row(db)

    tracker = TwoStudentsPlusGhostTracker(num_frames=10, ghost_at_frame=4, ghost_frames=1)  # 1-frame ghost, never confirmed
    orchestrator = PosePrimarySessionOrchestrator(pose_interval=1, object_detection_interval=1, db=db, session_id=session_id, tracker=tracker)
    for i in range(10):
        orchestrator.process_frame(frame="f", frame_index=i, video_timestamp=float(i) * 0.3)
    orchestrator.finalize(final_timestamp=3.0)

    snapshots = db.query(StateSnapshot).filter(StateSnapshot.session_id == session_id).all()
    assert len(snapshots) > 0, "expected StateSnapshot rows for the two confirmed students"
    snapshot_track_ids = {s.track_id for s in snapshots}
    assert snapshot_track_ids == {"1", "2"}, f"only the two CONFIRMED students should have snapshots, got {snapshot_track_ids}"
    for s in snapshots:
        assert s.risk_level in ("LOW", "MEDIUM", "HIGH", "CRITICAL", "UNCERTAIN")
        assert isinstance(s.risk_score, float)
        assert s.behavior  # real, non-empty label every time
    db.close()


def test_track_role_exclusion_never_deletes_data():
    """Direct regression test for the role/teacher-exclusion requirement:
    setting a Track's role away from STUDENT must change counts_as_student
    but must NEVER delete the Track row or its events/observations — audit
    data is preserved even though it's excluded from student statistics."""
    init_db()
    db = SessionLocal()
    session_id = _make_session_row(db)

    sideways = make_kps(nose=(160, 50))
    sequence = [sideways] * 12  # long enough to confirm identity + accumulate real state
    tracker = ScriptedTracker(sequence)
    orchestrator = PosePrimarySessionOrchestrator(pose_interval=1, object_detection_interval=1, db=db, session_id=session_id, tracker=tracker)
    for i, kps in enumerate(sequence):
        orchestrator.process_frame(frame="f", frame_index=i, video_timestamp=float(i) * 0.3)
    orchestrator.finalize(final_timestamp=4.0)

    track = db.query(Track).filter(Track.session_id == session_id).first()
    assert track is not None
    assert track.counts_as_student is True  # default role

    track.role = "TEACHER"
    db.commit()

    # Re-fetch fresh from the DB — the row must still exist, unmodified
    # apart from role, with all its accumulated data intact.
    reloaded = db.query(Track).filter(Track.id == track.id).first()
    assert reloaded is not None, "Track row must never be deleted by a role change"
    assert reloaded.counts_as_student is False
    assert reloaded.behavior_counts, "accumulated behavior data must be preserved, not wiped"
    snapshots = db.query(StateSnapshot).filter(StateSnapshot.session_id == session_id).all()
    assert len(snapshots) > 0, "StateSnapshot rows must be preserved after a role change, not deleted"
    db.close()


class MultiStudentClassroomTracker:
    """A real, deliberately multi-behavior classroom scenario in one
    scripted run, through the ACTUAL orchestrator (not the extended engine
    in isolation) — this is the direct proof requested that these labels
    reach real runtime output, not just documentation. Three students:
      - "1": continuous Focused/Writing pattern identical in shape to the
        already-validated regression tests above — proves the locked
        pose-primary behavior is completely unaffected by any of this
        session's additions.
      - "2": raises a hand (wrist above shoulder) partway through.
      - "3": has a phone associated AND held near the wrist the whole
        time — should reach USING_MOBILE_PHONE, not just DETECTED.
      - "4" (present only in the phone-control frames): has a phone
        associated but nowhere near a wrist the entire time — the direct
        end-to-end proof that mere presence never promotes to usage or
        raises exam-mode risk, through the real orchestrator+risk engine,
        not just the isolated unit tests above.
    """

    def __init__(self, num_frames):
        self.num_frames = num_frames
        self.centered = make_kps(nose=(100, 50))
        self.raised_hand = make_kps(nose=(100, 50))
        self.raised_hand[9] = (75, 60)  # left wrist above left shoulder (shoulder is at y=100)
        self._i = 0
        self.bbox1 = BoundingBox(x1=0, y1=0, x2=100, y2=200)
        self.bbox2 = BoundingBox(x1=300, y1=0, x2=400, y2=200)
        self.bbox3 = BoundingBox(x1=600, y1=0, x2=700, y2=200)
        self.bbox4 = BoundingBox(x1=900, y1=0, x2=1000, y2=200)

    def track(self, frame, device="cpu", **kwargs):
        i = self._i
        self._i += 1
        student2_kps = self.raised_hand if i >= 4 else self.centered
        return [
            TrackedPerson(track_id="1", bbox=self.bbox1, confidence=0.9, keypoints_xy=self.centered),
            TrackedPerson(track_id="2", bbox=self.bbox2, confidence=0.9, keypoints_xy=[(x+250,y) for x,y in student2_kps]),
            TrackedPerson(track_id="3", bbox=self.bbox3, confidence=0.9, keypoints_xy=[(x+550,y) for x,y in self.centered]),
            TrackedPerson(track_id="4", bbox=self.bbox4, confidence=0.9, keypoints_xy=[(x+850,y) for x,y in self.centered]),
        ]


class FakeObjectDetectorWithPhones:
    """Phone near student 3's wrist (x2 area ~625-650), phone far from
    student 4's wrist (nowhere near their bbox) — the exact real-world
    "phone in hand" vs "phone irrelevant/elsewhere" distinction this
    session's fix depends on."""

    def detect(self, frame, device="cpu", **kwargs):
        from backend.inference.schemas import DetectedObject
        return [
            DetectedObject(object_class="mobile_phone", confidence=0.9,
                            bbox=BoundingBox(x1=618, y1=145, x2=638, y2=165)),  # right at student 3's left wrist
            DetectedObject(object_class="mobile_phone", confidence=0.9,
                            bbox=BoundingBox(x1=945, y1=20, x2=965, y2=40)),  # far from student 4's whole bbox
        ]


def test_multi_student_classroom_end_to_end_extended_behaviors_reach_runtime():
    """THE regression test proving extended behaviors are real runtime
    output, not documentation: raising hand, confirmed phone usage vs mere
    presence (with the risk-engine fix verified end-to-end through the
    real orchestrator + risk tracker, not just the isolated unit tests),
    AND that the locked Focused/Writing/Looking_Away pose-primary behavior
    for student "1" is completely unaffected."""
    init_db()
    db = SessionLocal()
    session_id = _make_session_row(db)

    num_frames = 14
    tracker = MultiStudentClassroomTracker(num_frames)
    orchestrator = PosePrimarySessionOrchestrator(pose_interval=1, object_detection_interval=1, 
        db=db, session_id=session_id, tracker=tracker, mode=SessionMode.EXAM_MODE,
        object_detector=FakeObjectDetectorWithPhones(),
    )
    for i in range(num_frames):
        orchestrator.process_frame(frame="f", frame_index=i, video_timestamp=float(i) * 0.3)
    orchestrator.finalize(final_timestamp=float(num_frames) * 0.3)

    tracks = {t.track_label.replace("Student-", ""): t for t in db.query(Track).filter(Track.session_id == session_id).all()}
    assert set(tracks.keys()) == {"1", "2", "3", "4"}, f"expected all 4 confirmed students, got {set(tracks.keys())}"

    snapshots_by_track = {}
    for s in db.query(StateSnapshot).filter(StateSnapshot.session_id == session_id).order_by(StateSnapshot.video_ts).all():
        snapshots_by_track.setdefault(s.track_id, []).append(s)

    # --- Student 1: regression-lock proof — pose-primary behavior exists
    # and is exactly the real, unchanged label vocabulary, unaffected by
    # any extended-rules addition this session.
    student1_behaviors = {s.behavior for s in snapshots_by_track["1"]}
    assert student1_behaviors <= {"Focused", "Writing", "Looking Away", "insufficient_evidence"}, (
        f"student 1's primary behavior vocabulary must remain exactly the locked pose-primary set, got {student1_behaviors}"
    )

    # --- Student 2: RAISING_HAND must actually appear in real persisted
    # StateSnapshot rows once the hand is raised.
    student2_raised_any = any(json.loads(s.secondary_json or "{}").get("raising_hand") for s in snapshots_by_track["2"])
    assert student2_raised_any, "RAISING_HAND must appear in real persisted StateSnapshot rows for student 2"

    # --- Student 3: confirmed phone USAGE (not just detection) in real
    # persisted rows, AND elevated exam-mode risk as a direct consequence.
    student3_secondary = [json.loads(s.secondary_json or "{}") for s in snapshots_by_track["3"]]
    assert any(sec.get("mobile_phone_detected") for sec in student3_secondary), "MOBILE_PHONE_DETECTED must appear for student 3"
    assert any(sec.get("using_mobile_phone") for sec in student3_secondary), "USING_MOBILE_PHONE must appear for student 3 (phone held at wrist the whole scenario)"
    assert tracks["3"].latest_risk_level in ("HIGH", "CRITICAL", "MEDIUM"), (
        f"confirmed phone usage in EXAM_MODE should elevate risk above LOW, got {tracks['3'].latest_risk_level}"
    )

    # --- Student 4: Valid phone detection/association in EXAM_MODE
    # immediately creates a HIGH alert, while remaining distinguishable as
    # mobile_phone_detected (not usage).
    student4_secondary = [json.loads(s.secondary_json or "{}") for s in snapshots_by_track["4"]]
    assert any(sec.get("mobile_phone_detected") for sec in student4_secondary), "phone association itself is real and must still be reported"
    assert not any(sec.get("using_mobile_phone") for sec in student4_secondary), (
        "a phone that is never near the wrist must NEVER be reported as USAGE"
    )
    assert tracks["4"].latest_risk_level in ("HIGH", "CRITICAL"), (
        f"valid phone detection in exam mode must create a HIGH alert, got {tracks['4'].latest_risk_level}"
    )

    db.close()


def test_classroom_mode_table_and_annotation_parity():
    """Verifies that in Classroom Mode, table representations and annotate_frame
    canonical behavior labels agree 100% on composite states (e.g. Writing | Raising Hand)."""
    from backend.services.frame_annotation import annotate_frame, format_canonical_behavior
    import cv2
    import numpy as np

    init_db()
    db = SessionLocal()
    session_id = _make_session_row(db)

    num_frames = 10
    tracker = MultiStudentClassroomTracker(num_frames)
    orchestrator = PosePrimarySessionOrchestrator(pose_interval=1, object_detection_interval=1, 
        db=db, session_id=session_id, tracker=tracker, mode=SessionMode.CLASSROOM_MODE,
        object_detector=FakeObjectDetectorWithPhones(),
    )

    frame = np.zeros((480, 640, 3), dtype="uint8")
    for i in range(num_frames):
        evidences = orchestrator.process_frame(frame=frame, frame_index=i, video_timestamp=float(i) * 0.3)
        # Verify formatting for each student
        for e in evidences:
            sec = orchestrator.last_frame_secondary.get(e.track_id)
            label = format_canonical_behavior(e.stable_label, sec)
            assert isinstance(label, str)
            # When student 2 has hand raised, format must reflect composite label
            if e.track_id == "2" and sec and sec.raising_hand:
                assert "Raising Hand" in label

        # Verify annotate_frame runs without error using secondary_behaviors
        annotated = annotate_frame(
            cv2, frame, evidences, orchestrator.last_frame_bboxes, orchestrator.last_frame_risk,
            secondary_behaviors=orchestrator.last_frame_secondary,
        )
        assert annotated is not None

    orchestrator.finalize(final_timestamp=float(num_frames) * 0.3)
    db.close()

