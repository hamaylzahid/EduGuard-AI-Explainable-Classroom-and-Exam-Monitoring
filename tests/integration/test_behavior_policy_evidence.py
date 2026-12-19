from pathlib import Path
import json
import numpy as np
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from backend.database.models import Base, RiskEvent, Evidence, StateSnapshot, User, MonitoringSession
from backend.inference.tracking import TrackedPerson
from backend.inference.schemas import BoundingBox, SessionMode
from backend.services.pose_primary_orchestrator import PosePrimarySessionOrchestrator
from tests.unit.test_behavior_policy_regressions import kps, obj


@pytest.fixture
def db():
    engine = create_engine("sqlite:///:memory:")
    with engine.connect() as connection:
        connection.exec_driver_sql("PRAGMA foreign_keys=ON")
    Base.metadata.create_all(engine)
    with Session(engine) as session:
        session.add(User(id="u", email="policy@example.com", hashed_password="x"))
        session.commit()
        session.add(MonitoringSession(id="s", teacher_id="u", mode="EXAM_MODE", source_type="UPLOADED_VIDEO"))
        session.commit()
        yield session
    engine.dispose()


class Tracker:
    def __init__(self, turning=False):
        self.turning = turning
        self.calls = 0

    def track(self, frame, **kwargs):
        self.calls += 1
        points = kps()
        if self.turning:
            points[0] = (160, 50)
        return [TrackedPerson("1", BoundingBox(x1=40,y1=20,x2=180,y2=320),
                              .9, points, [.9]*17)]


class Objects:
    def __init__(self, phone):
        self.phone = phone

    def detect(self, frame, **kwargs):
        return [obj("mobile_phone")] if self.phone else []


@pytest.mark.parametrize("mode,phone,turning,alert", [
    (SessionMode.CLASSROOM_MODE,True,False,True),
    (SessionMode.CLASSROOM_MODE,False,True,False),
    (SessionMode.EXAM_MODE,True,False,True),
    (SessionMode.EXAM_MODE,False,True,True),
    (SessionMode.EXAM_MODE,False,False,False),
])
def test_immediate_alert_real_snapshot_and_eof(db,tmp_path,monkeypatch,mode,phone,turning,alert):
    from backend.config.settings import settings
    import cv2
    monkeypatch.setattr(settings,"evidence_dir",str(tmp_path))
    callbacks = []
    orch = PosePrimarySessionOrchestrator(db,"s",Tracker(turning),mode=mode,
        object_detector=Objects(phone),pose_interval=1,object_detection_interval=1,
        on_event_persisted=lambda row: callbacks.append((row.id,row.has_evidence)))
    for i in range(12):
        orch.process_frame(np.full((350,350,3),i*10,dtype=np.uint8),i,i*.1)
    events = db.query(RiskEvent).all()
    assert len(events) == int(alert)  # saved before finalize or risk release
    if alert:
        row = events[0]
        assert row.status == "OPEN" and row.risk_level == "HIGH"
        assert row.track is not None and row.stable_track_id == "1"
        assert row.track.alert_count == 1
        from backend.api.schemas import RiskEventOut
        assert RiskEventOut.model_validate(row).track_id == "1"
        assert callbacks == [(row.id,True)]
        saved = db.query(Evidence).one()
        assert Path(saved.snapshot_path).is_file()
        image = cv2.imread(saved.snapshot_path)
        trigger_index = 2 if phone else 9
        assert image[-1,-1,0] == pytest.approx(trigger_index*10,abs=2)
        assert row.start_video_ts == pytest.approx(trigger_index*.1)
        assert orch.last_canonical_frame.tracks[0].risk_level == "HIGH"
    orch.finalize(1.2)
    assert db.query(RiskEvent).count() == int(alert)
    if alert:
        assert events[0].status == "CLOSED"
        assert db.query(Evidence).count() == 1
    for snap in db.query(StateSnapshot).all():
        if phone:
            assert snap.risk_level == "HIGH"
            assert json.loads(snap.secondary_json)["mobile_phone_detected"]


def test_cached_pose_cannot_confirm_identity_or_turning(db):
    tracker = Tracker(True)
    orch = PosePrimarySessionOrchestrator(db,"s",tracker,mode=SessionMode.EXAM_MODE,
                                        pose_interval=10,object_detection_interval=10)
    frame = np.zeros((350,350,3),dtype=np.uint8)
    for i in range(10):
        orch.process_frame(frame,i,i*.04)
    assert tracker.calls == 1
    assert not orch.last_canonical_frame.tracks
    assert not orch.last_frame_secondary["1"].turning_around
    assert db.query(RiskEvent).count() == 0


def test_interactions_reach_canonical_snapshot_and_track(db):
    class PairTracker:
        def track(self,frame,**kwargs):
            left,right = kps(),kps()
            left[0] = (120,50); right[0] = (80,50)
            return [TrackedPerson("1",BoundingBox(x1=0,y1=0,x2=100,y2=320),.9,left),
                    TrackedPerson("2",BoundingBox(x1=120,y1=0,x2=220,y2=320),.9,right)]
    orch = PosePrimarySessionOrchestrator(db,"s",PairTracker(),pose_interval=1)
    for i in range(9):
        orch.process_frame(np.zeros((350,350,3),dtype=np.uint8),i,i*.1)
    for track in orch.last_canonical_frame.tracks:
        assert track.secondary_behaviors["peer_interaction"]
        assert track.active_behaviors == "Possible Peer Interaction"
        assert track.risk_level == "LOW"
    orch.finalize(.9)
    snapshots = db.query(StateSnapshot).filter(StateSnapshot.video_ts == .8).all()
    assert len(snapshots) == 2
    assert all(json.loads(s.secondary_json)["peer_interaction"] for s in snapshots)


def test_phone_arriving_during_turning_creates_its_own_snapshot(db,tmp_path,monkeypatch):
    from backend.config.settings import settings
    monkeypatch.setattr(settings,"evidence_dir",str(tmp_path))
    objects = Objects(False)
    orch = PosePrimarySessionOrchestrator(db,"s",Tracker(True),mode=SessionMode.EXAM_MODE,
        object_detector=objects,pose_interval=1,object_detection_interval=1)
    for i in range(12):
        orch.process_frame(np.full((350,350,3),i,dtype=np.uint8),i,i*.1)
    assert db.query(RiskEvent).count() == 1
    objects.phone = True
    orch.process_frame(np.full((350,350,3),120,dtype=np.uint8),12,1.2)
    events = db.query(RiskEvent).order_by(RiskEvent.start_video_ts).all()
    assert len(events) == 2
    assert events[0].status == "CLOSED" and events[1].status == "OPEN"
    assert any("mobile_phone" in reason for reason in events[1].reasons)
    assert db.query(Evidence).count() == 2
    assert all(Path(event.evidence.snapshot_path).is_file() for event in events)
