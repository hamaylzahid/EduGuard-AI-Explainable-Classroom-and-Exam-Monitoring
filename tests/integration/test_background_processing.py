import asyncio
import os
import uuid
from pathlib import Path

os.environ.setdefault("DATABASE_URL", f"sqlite:///./data/test_bgproc_{uuid.uuid4().hex[:8]}.db")

from backend.api.pose_primary_video_routes import _run_processing_in_background  # noqa: E402
from backend.database.models import MonitoringSession, User  # noqa: E402
from backend.database.session import SessionLocal, init_db  # noqa: E402
from backend.inference.schemas import BoundingBox, SessionMode  # noqa: E402
from backend.inference.tracking import TrackedPerson  # noqa: E402
from backend.services.ws_manager import manager as ws_manager  # noqa: E402

init_db()


def make_kps(nose=(100, 50)):
    k = [None] * 13
    k[0] = nose
    k[5], k[6] = (80, 100), (120, 100)
    k[9], k[10] = (80, 150), (120, 150)
    k[11], k[12] = (80, 200), (120, 200)
    k[1], k[2], k[3], k[4] = (95, 40), (105, 40), (90, 45), (110, 45)
    k[7], k[8] = (75, 130), (125, 130)
    return k


class FakeCapture:
    """Stands in for cv2.VideoCapture without needing a real video file or
    OpenCV codec support — same duck-typed interface the route code uses.
    Returns a real small numpy array as the "frame" (not a placeholder
    string) so this fixture matches what cv2.VideoCapture.read() actually
    returns in production — a fake_frame_object string here previously hid
    a real bug (annotation code crashing the whole processing loop instead
    of just skipping the preview) by never exercising that code path
    realistically."""
    def __init__(self, n_frames=10):
        self._n = n_frames
        self._i = 0

    def isOpened(self):
        return True

    def get(self, prop):
        return 10.0  # pretend FPS=10 regardless of which CAP_PROP is asked

    def read(self):
        if self._i >= self._n:
            return False, None
        self._i += 1
        import numpy as np
        return True, np.zeros((64, 64, 3), dtype="uint8")

    def release(self):
        pass


class FakeTracker:
    def track(self, frame, device="cpu", **kwargs):
        return [TrackedPerson(track_id="1", bbox=BoundingBox(x1=0, y1=0, x2=100, y2=200), confidence=0.9, keypoints_xy=make_kps())]


def _make_session(db):
    user = User(email=f"bg{uuid.uuid4().hex[:6]}@example.com", hashed_password="x")
    db.add(user)
    db.commit()
    db.refresh(user)
    session = MonitoringSession(teacher_id=user.id, mode="CLASSROOM_MODE", source_type="UPLOADED_VIDEO", source_reference="fake.mp4")
    db.add(session)
    db.commit()
    db.refresh(session)
    return session.id


def test_background_processing_broadcasts_progress_and_completion(monkeypatch, tmp_path):
    db = SessionLocal()
    session_id = _make_session(db)
    db.close()

    import cv2
    monkeypatch.setattr(cv2, "VideoCapture", lambda path: FakeCapture(n_frames=5))
    monkeypatch.setattr("backend.api.pose_primary_video_routes.settings.output_video_dir", str(tmp_path))

    received = []

    async def collect():
        class FakeWS:
            async def accept(self):
                pass

            async def send_json(self, message):
                received.append(message)

        ws = FakeWS()
        await ws_manager.connect(session_id, ws)

        loop = asyncio.get_event_loop()
        _run_processing_in_background(
            session_id=session_id, video_path="fake.mp4", mode=SessionMode.CLASSROOM_MODE,
            tracker=FakeTracker(), classifier=None, object_detector=None, loop=loop,
        )
        await asyncio.sleep(0.05)

    asyncio.run(collect())

    frame_updates = [m for m in received if m.get("type") == "frame_update"]
    completed = [m for m in received if m.get("type") == "completed"]
    assert len(frame_updates) >= 1
    assert all("progress" in message and "fps" in message for message in frame_updates)
    assert frame_updates[-1]["tracks"][0]["track_id"] == "1"
    assert frame_updates[-1]["tracks"][0]["behavior"] == "Focused"
    # Uploaded-video processing deliberately sends lightweight progress JSON;
    # annotated frames are written to the final output video instead of being
    # streamed once per source frame.
    assert not any(message.get("type") == "annotated_frame" for message in received)
    assert len(completed) == 1
    assert completed[0]["frames_read"] == 5
    assert completed[0]["has_output_video"] is True
    db = SessionLocal()
    stored = db.query(MonitoringSession).filter(MonitoringSession.id == session_id).first()
    assert stored is not None and stored.output_video_path
    assert Path(stored.output_video_path).exists()
    db.close()


class SidewaysThenCenteredTracker:
    """Drives PosePrimaryBehaviorEngine's own temporal stabilizer to a real
    confirmed Looking_Away, then centered — used to prove the alert
    broadcast carries the RAG explanation end-to-end through the actual
    background processing entrypoint (not just the orchestrator directly)."""
    def __init__(self):
        centered = make_kps(nose=(100, 50))
        sideways = make_kps(nose=(160, 50))
        self._seq = iter([centered] * 3 + [sideways] * 12)

    def track(self, frame, device="cpu", **kwargs):
        try:
            kps = next(self._seq)
        except StopIteration:
            kps = make_kps()
        return [TrackedPerson(track_id="1", bbox=BoundingBox(x1=0, y1=0, x2=100, y2=200), confidence=0.9, keypoints_xy=kps)]


def test_background_processing_alert_broadcast_includes_rag_explanation(monkeypatch):
    """End-to-end via the ACTUAL API entrypoint (not the orchestrator
    directly): EXAM_MODE + confirmed Looking_Away -> HIGH event -> alert
    broadcast that carries the real RAG explanation, proving the fix
    reaches the exact code path the frontend listens to."""
    db = SessionLocal()
    session_id = _make_session(db)
    db.close()

    import cv2
    monkeypatch.setattr(cv2, "VideoCapture", lambda path: FakeCapture(n_frames=30))

    received = []

    async def collect():
        class FakeWS:
            async def accept(self):
                pass

            async def send_json(self, message):
                received.append(message)

        ws = FakeWS()
        await ws_manager.connect(session_id, ws)

        loop = asyncio.get_event_loop()
        _run_processing_in_background(
            session_id=session_id, video_path="fake.mp4", mode=SessionMode.EXAM_MODE,
            tracker=SidewaysThenCenteredTracker(), classifier=None, object_detector=None, loop=loop,
        )
        await asyncio.sleep(0.05)

    asyncio.run(collect())

    alerts = [m for m in received if m.get("type") == "alert"]
    assert len(alerts) >= 1
    assert alerts[0]["risk_level"] in ("HIGH", "CRITICAL")
    assert "rag_explanation" in alerts[0]
    assert alerts[0]["rag_explanation"] is not None
    # Immediate alert has a deterministic explanation before remote RAG enrichment.
    assert "Turning Around" in alerts[0]["rag_explanation"]
