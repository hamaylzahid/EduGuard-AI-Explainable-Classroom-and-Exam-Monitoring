import os
import uuid

os.environ.setdefault("DATABASE_URL", f"sqlite:///./data/test_pp_video_{uuid.uuid4().hex[:8]}.db")

from backend.database.session import init_db  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from backend.main import app  # noqa: E402

init_db()
client = TestClient(app)


def _auth_headers(email="ppvideouser@example.com"):
    client.post("/auth/register", json={"email": email, "password": "testpass123"})
    r = client.post("/auth/login", json={"email": email, "password": "testpass123"})
    return {"Authorization": f"Bearer {r.json()['access_token']}"}


def test_process_pose_primary_without_upload_returns_422():
    headers = _auth_headers()
    r = client.post("/sessions", headers=headers, json={"mode": "CLASSROOM_MODE", "source_type": "UPLOADED_VIDEO"})
    session_id = r.json()["id"]
    r = client.post(f"/videos/{session_id}/process-pose-primary", headers=headers)
    assert r.status_code == 422


def test_process_pose_primary_without_weights_fails_safely():
    headers = _auth_headers()
    r = client.post("/sessions", headers=headers, json={"mode": "CLASSROOM_MODE", "source_type": "UPLOADED_VIDEO"})
    session_id = r.json()["id"]
    files = {"file": ("clip.mp4", b"fake bytes", "video/mp4")}
    client.post(f"/videos/{session_id}/upload", headers=headers, files=files)

    r = client.post(f"/videos/{session_id}/process-pose-primary", headers=headers)
    # Same environment-dependent-but-always-safe contract as the CBA path:
    # 503 if Pose weights/ultralytics missing, 422 if the (fake) video can't
    # be opened once model loading succeeds — never a fabricated 200.
    assert r.status_code in (503, 422)


def test_process_pose_primary_respects_session_ownership():
    headers_a = _auth_headers("ppowner@example.com")
    headers_b = _auth_headers("ppother@example.com")
    r = client.post("/sessions", headers=headers_a, json={"mode": "CLASSROOM_MODE", "source_type": "UPLOADED_VIDEO"})
    session_id = r.json()["id"]
    r = client.post(f"/videos/{session_id}/process-pose-primary", headers=headers_b)
    assert r.status_code == 404
