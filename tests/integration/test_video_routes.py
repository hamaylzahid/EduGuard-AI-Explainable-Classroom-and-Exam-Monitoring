import os
import uuid

os.environ.setdefault("DATABASE_URL", f"sqlite:///./data/test_video_{uuid.uuid4().hex[:8]}.db")

from backend.database.session import init_db  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from backend.main import app  # noqa: E402

init_db()
client = TestClient(app)


def _auth_headers(email="videouser@example.com"):
    client.post("/auth/register", json={"email": email, "password": "testpass123"})
    r = client.post("/auth/login", json={"email": email, "password": "testpass123"})
    return {"Authorization": f"Bearer {r.json()['access_token']}"}


def test_upload_rejects_disallowed_extension():
    headers = _auth_headers()
    r = client.post("/sessions", headers=headers, json={"mode": "EXAM_MODE", "source_type": "UPLOADED_VIDEO"})
    session_id = r.json()["id"]

    files = {"file": ("malware.exe", b"not a video", "application/octet-stream")}
    r = client.post(f"/videos/{session_id}/upload", headers=headers, files=files)
    assert r.status_code == 422


def test_upload_accepts_mp4_and_stores_it():
    headers = _auth_headers()
    r = client.post("/sessions", headers=headers, json={"mode": "EXAM_MODE", "source_type": "UPLOADED_VIDEO"})
    session_id = r.json()["id"]

    files = {"file": ("clip.mp4", b"fake bytes, not a real decodable video", "video/mp4")}
    r = client.post(f"/videos/{session_id}/upload", headers=headers, files=files)
    assert r.status_code == 200
    assert r.json()["status"] == "UPLOADED"


def test_process_without_upload_returns_422():
    headers = _auth_headers()
    r = client.post("/sessions", headers=headers, json={"mode": "EXAM_MODE", "source_type": "UPLOADED_VIDEO"})
    session_id = r.json()["id"]
    r = client.post(f"/videos/{session_id}/process", headers=headers)
    assert r.status_code == 422


def test_process_without_weights_fails_safely_not_fake():
    """Critical spec §9/§80 behavior: never a fabricated success response.

    This test's outcome legitimately depends on the local environment:
    - No real weights / no ultralytics installed -> model loading fails ->
      503 with a clear "not installed"/"not found" message.
    - Real weights ARE present (e.g. on a dev machine with models/ populated)
      -> model loading succeeds, and the endpoint correctly proceeds to try
      opening the uploaded file with OpenCV. Since the uploaded bytes here
      are deliberately not a real video, that fails too -> 422 with a clear
      "Could not open video" message.
    Both are safe, honest failures — neither is a 200 with fabricated
    results. That's the actual invariant this test protects; the specific
    status code depends on which stage fails first in a given environment.
    """
    headers = _auth_headers()
    r = client.post("/sessions", headers=headers, json={"mode": "EXAM_MODE", "source_type": "UPLOADED_VIDEO"})
    session_id = r.json()["id"]

    files = {"file": ("clip.mp4", b"fake bytes", "video/mp4")}
    client.post(f"/videos/{session_id}/upload", headers=headers, files=files)

    r = client.post(f"/videos/{session_id}/process", headers=headers)
    assert r.status_code in (503, 422)  # never 200 with a fabricated result
    detail = r.json()["detail"]
    if r.status_code == 503:
        assert "not installed" in detail or "not found" in detail
    else:
        assert "Could not open video" in detail or "codec" in detail


def test_get_video_file_serves_the_real_uploaded_bytes():
    headers = _auth_headers()
    r = client.post("/sessions", headers=headers, json={"mode": "CLASSROOM_MODE", "source_type": "UPLOADED_VIDEO"})
    session_id = r.json()["id"]

    file_bytes = b"real video bytes go here, not a placeholder"
    files = {"file": ("clip.mp4", file_bytes, "video/mp4")}
    client.post(f"/videos/{session_id}/upload", headers=headers, files=files)

    r = client.get(f"/videos/{session_id}/file", headers=headers)
    assert r.status_code == 200
    assert r.content == file_bytes  # the exact uploaded bytes, not a copy/transcode


def test_get_video_file_without_upload_returns_404():
    headers = _auth_headers()
    r = client.post("/sessions", headers=headers, json={"mode": "CLASSROOM_MODE", "source_type": "UPLOADED_VIDEO"})
    session_id = r.json()["id"]
    r = client.get(f"/videos/{session_id}/file", headers=headers)
    assert r.status_code == 404


def test_get_video_file_respects_ownership():
    headers_a = _auth_headers("fileowner@example.com")
    headers_b = _auth_headers("fileother@example.com")
    r = client.post("/sessions", headers=headers_a, json={"mode": "CLASSROOM_MODE", "source_type": "UPLOADED_VIDEO"})
    session_id = r.json()["id"]
    files = {"file": ("clip.mp4", b"x", "video/mp4")}
    client.post(f"/videos/{session_id}/upload", headers=headers_a, files=files)

    r = client.get(f"/videos/{session_id}/file", headers=headers_b)
    assert r.status_code == 404
