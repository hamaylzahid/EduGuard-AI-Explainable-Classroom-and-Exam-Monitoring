import json
import os
import uuid

os.environ["DATABASE_URL"] = f"sqlite:///./data/test_integration_{uuid.uuid4().hex[:8]}.db"

from fastapi.testclient import TestClient  # noqa: E402

from backend.database.models import RiskEvent, MonitoringSession  # noqa: E402
from backend.database.session import SessionLocal, init_db  # noqa: E402
from backend.main import app  # noqa: E402

client = TestClient(app)


def _register_and_login(email="teacher1@example.com", password="testpass123"):
    client.post("/auth/register", json={"email": email, "password": password, "full_name": "Test Teacher"})
    resp = client.post("/auth/login", json={"email": email, "password": password})
    assert resp.status_code == 200
    return resp.json()["access_token"]


def test_full_flow_register_session_event_review():
    init_db()
    token = _register_and_login()
    headers = {"Authorization": f"Bearer {token}"}

    # create a session
    resp = client.post(
        "/sessions",
        headers=headers,
        json={"mode": "EXAM_MODE", "source_type": "UPLOADED_VIDEO", "source_reference": "demo.mp4"},
    )
    assert resp.status_code == 201
    session_id = resp.json()["id"]

    # manually insert a risk event directly via DB (event creation happens
    # via the pipeline in production; no video processing exists yet to
    # generate one through the API)
    db = SessionLocal()
    session_row = db.query(MonitoringSession).filter(MonitoringSession.id == session_id).first()
    event = RiskEvent(
        session_id=session_id,
        track_id="1",
        start_video_ts=10.0,
        end_video_ts=25.0,
        risk_level="HIGH",
        peak_score=0.72,
        ai_reasons_json=json.dumps(["Sustained deviation totaling 15.0s", "3 repeated occurrences"]),
        status="CLOSED",
    )
    db.add(event)
    db.commit()
    event_id = event.id
    db.close()

    # list events for the session
    resp = client.get(f"/events/session/{session_id}", headers=headers)
    assert resp.status_code == 200
    assert len(resp.json()) == 1
    assert resp.json()[0]["risk_level"] == "HIGH"
    assert resp.json()[0]["reasons"] == ["Sustained deviation totaling 15.0s", "3 repeated occurrences"]

    # submit a teacher review
    resp = client.post(
        f"/events/{event_id}/review",
        headers=headers,
        json={"decision": "SUSPICIOUS_FURTHER_REVIEW", "reason": "Needs more evidence"},
    )
    assert resp.status_code == 200
    assert resp.json()["decision"] == "SUSPICIOUS_FURTHER_REVIEW"

    # reviewing again must be rejected (reviews are immutable)
    resp2 = client.post(
        f"/events/{event_id}/review",
        headers=headers,
        json={"decision": "DISMISSED_FALSE_ALARM"},
    )
    assert resp2.status_code == 409

    # verify the original AI event data was never overwritten by the review
    resp3 = client.get(f"/events/{event_id}", headers=headers)
    assert resp3.json()["risk_level"] == "HIGH"
    assert resp3.json()["peak_score"] == 0.72


def test_cannot_access_another_teachers_session():
    token_a = _register_and_login(email="teacherA@example.com")
    token_b = _register_and_login(email="teacherB@example.com")

    resp = client.post(
        "/sessions",
        headers={"Authorization": f"Bearer {token_a}"},
        json={"mode": "CLASSROOM_MODE", "source_type": "WEBCAM"},
    )
    session_id = resp.json()["id"]

    resp2 = client.get(f"/sessions/{session_id}", headers={"Authorization": f"Bearer {token_b}"})
    assert resp2.status_code == 404  # not leaked as 403 either — just not found


def test_unauthenticated_request_rejected():
    resp = client.get("/sessions")
    assert resp.status_code in (401, 403)  # HTTPBearer with auto_error=False + our check -> 401


def test_auth_me_returns_real_account_info():
    token = _register_and_login(email="meuser@example.com")
    resp = client.get("/auth/me", headers={"Authorization": f"Bearer {token}"})
    assert resp.status_code == 200
    assert resp.json()["email"] == "meuser@example.com"


def test_auth_me_requires_authentication():
    resp = client.get("/auth/me")
    assert resp.status_code in (401, 403)
