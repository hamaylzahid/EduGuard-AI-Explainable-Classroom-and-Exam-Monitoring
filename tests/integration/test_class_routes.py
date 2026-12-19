import os
import uuid

os.environ.setdefault("DATABASE_URL", f"sqlite:///./data/test_class_{uuid.uuid4().hex[:8]}.db")

from backend.database.session import init_db  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from backend.main import app  # noqa: E402

init_db()
client = TestClient(app)


def _auth_headers(email="classuser@example.com"):
    client.post("/auth/register", json={"email": email, "password": "testpass123"})
    r = client.post("/auth/login", json={"email": email, "password": "testpass123"})
    return {"Authorization": f"Bearer {r.json()['access_token']}"}


def test_create_and_list_class():
    headers = _auth_headers()
    r = client.post("/classes", headers=headers, json={
        "name": "CS101 - Section A", "course": "Intro to CS", "room": "B204", "student_count": 28,
    })
    assert r.status_code == 201
    class_id = r.json()["id"]
    assert r.json()["student_count"] == 28

    r = client.get("/classes", headers=headers)
    assert r.status_code == 200
    assert any(c["id"] == class_id for c in r.json())


def test_session_can_link_to_a_real_class():
    headers = _auth_headers()
    r = client.post("/classes", headers=headers, json={"name": "Exam Hall 1"})
    class_id = r.json()["id"]

    r = client.post("/sessions", headers=headers, json={
        "mode": "EXAM_MODE", "source_type": "UPLOADED_VIDEO", "class_id": class_id,
    })
    assert r.status_code == 201
    assert r.json()["class_id"] == class_id


def test_session_with_unknown_class_id_rejected():
    headers = _auth_headers()
    r = client.post("/sessions", headers=headers, json={
        "mode": "CLASSROOM_MODE", "source_type": "UPLOADED_VIDEO", "class_id": "nonexistent-id",
    })
    assert r.status_code == 404


def test_session_without_class_id_still_works():
    """Backward compatibility: sessions don't require a class."""
    headers = _auth_headers()
    r = client.post("/sessions", headers=headers, json={"mode": "CLASSROOM_MODE", "source_type": "WEBCAM"})
    assert r.status_code == 201
    assert r.json()["class_id"] is None


def test_cannot_use_another_teachers_class():
    headers_a = _auth_headers("classowner@example.com")
    headers_b = _auth_headers("classother@example.com")
    r = client.post("/classes", headers=headers_a, json={"name": "Private Class"})
    class_id = r.json()["id"]

    r = client.post("/sessions", headers=headers_b, json={
        "mode": "CLASSROOM_MODE", "source_type": "WEBCAM", "class_id": class_id,
    })
    assert r.status_code == 404
