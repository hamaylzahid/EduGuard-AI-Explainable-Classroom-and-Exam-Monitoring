import base64
import io
import os
import uuid

os.environ.setdefault("DATABASE_URL", f"sqlite:///./data/test_live_{uuid.uuid4().hex[:8]}.db")

from backend.database.session import init_db  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from backend.main import app  # noqa: E402
from backend.services.live_session_manager import live_sessions  # noqa: E402

init_db()
# Unlike other integration test files (which skip the lifespan entirely
# and just call init_db() themselves), this file needs the real startup
# event to fire so backend.services.ws_manager.set_main_loop() captures a
# real event loop — required by /live/*/start and /stop, which schedule
# WebSocket broadcasts via that loop. __enter__() runs the lifespan
# startup synchronously without needing every test function to take a
# `with` block.
client = TestClient(app).__enter__()


def _auth_headers(email="liveuser@example.com"):
    client.post("/auth/register", json={"email": email, "password": "testpass123"})
    r = client.post("/auth/login", json={"email": email, "password": "testpass123"})
    return {"Authorization": f"Bearer {r.json()['access_token']}"}


def _tiny_jpeg_base64() -> str:
    from PIL import Image
    buf = io.BytesIO()
    Image.new("RGB", (32, 32), color=(0, 0, 0)).save(buf, format="JPEG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def test_start_live_session_fails_safely_or_succeeds_depending_on_real_environment():
    """This test's outcome legitimately depends on whether real Pose weights
    exist in this environment — unlike video processing, starting a live
    session touches no video file at all, so there's nothing else that can
    fail once model loading succeeds. On a machine with no weights (this
    sandbox), model loading fails -> 503, and that's what's being verified.
    On a machine WITH real weights configured, model loading correctly
    succeeds -> 200 is the correct, safe response, not a bug — asserting a
    hard 503 there would be asserting a false requirement. This checks
    whichever is actually true and, on success, cleans up the live session
    it started so it doesn't leak state into other tests."""
    headers = _auth_headers()
    r = client.post("/sessions", headers=headers, json={"mode": "CLASSROOM_MODE", "source_type": "WEBCAM"})
    session_id = r.json()["id"]

    from pathlib import Path
    from backend.config.settings import settings
    try:
        import ultralytics  # noqa: F401
        weights_available = Path(settings.eduguard_pose_model).exists()
    except ImportError:
        weights_available = False

    r = client.post(f"/live/{session_id}/start", headers=headers)
    if weights_available:
        assert r.status_code == 200
        assert r.json()["status"] == "LIVE_STARTED"
        client.post(f"/live/{session_id}/stop", headers=headers)  # clean up so state doesn't leak
    else:
        assert r.status_code == 503


def test_frame_without_active_session_returns_404():
    headers = _auth_headers()
    image_b64 = _tiny_jpeg_base64()
    r = client.post("/live/nonexistent-session/frame", headers=headers, json={"image_base64": image_b64})
    assert r.status_code == 404


def test_frame_with_undecodable_payload_returns_422():
    headers = _auth_headers()
    r = client.post("/sessions", headers=headers, json={"mode": "CLASSROOM_MODE", "source_type": "WEBCAM"})
    session_id = r.json()["id"]

    from backend.database.session import SessionLocal
    from backend.services.pose_primary_orchestrator import PosePrimarySessionOrchestrator

    class FakeTracker:
        def track(self, frame, device="cpu", **kwargs):
            return []

    db = SessionLocal()
    orchestrator = PosePrimarySessionOrchestrator(db=db, session_id=session_id, tracker=FakeTracker())
    live_sessions.register(session_id, orchestrator)
    try:
        r = client.post(f"/live/{session_id}/frame", headers=headers, json={"image_base64": "not-valid-base64-image!!"})
        assert r.status_code == 422
    finally:
        live_sessions.end(session_id)
        db.close()


def test_full_live_frame_cycle_with_fake_tracker_persists_state_across_frames():
    headers = _auth_headers()
    r = client.post("/sessions", headers=headers, json={"mode": "CLASSROOM_MODE", "source_type": "WEBCAM"})
    session_id = r.json()["id"]

    from backend.database.session import SessionLocal
    from backend.services.pose_primary_orchestrator import PosePrimarySessionOrchestrator
    from backend.inference.schemas import BoundingBox
    from backend.inference.tracking import TrackedPerson

    def make_kps():
        k = [None] * 13
        k[0] = (100, 50)
        k[5], k[6] = (80, 100), (120, 100)
        k[9], k[10] = (80, 150), (120, 150)
        k[11], k[12] = (80, 200), (120, 200)
        k[1], k[2], k[3], k[4] = (95, 40), (105, 40), (90, 45), (110, 45)
        k[7], k[8] = (75, 130), (125, 130)
        return k

    class FakeTracker:
        def track(self, frame, device="cpu", **kwargs):
            return [TrackedPerson(track_id="1", bbox=BoundingBox(x1=0, y1=0, x2=100, y2=200), confidence=0.9, keypoints_xy=make_kps())]

    db = SessionLocal()
    orchestrator = PosePrimarySessionOrchestrator(db=db, session_id=session_id, tracker=FakeTracker())
    live_sessions.register(session_id, orchestrator)

    image_b64 = _tiny_jpeg_base64()
    try:
        for i in range(5):
            r = client.post(f"/live/{session_id}/frame", headers=headers, json={"image_base64": image_b64})
            assert r.status_code == 200
            assert r.json()["frame_index"] == i
            assert r.json()["tracks_detected"] == 1

        assert "1" in orchestrator.last_frame_bboxes
    finally:
        r = client.post(f"/live/{session_id}/stop", headers=headers)
        assert r.status_code == 200
        assert r.json()["status"] == "COMPLETED"
        db.close()

    r = client.post(f"/live/{session_id}/stop", headers=headers)
    assert r.status_code == 404
