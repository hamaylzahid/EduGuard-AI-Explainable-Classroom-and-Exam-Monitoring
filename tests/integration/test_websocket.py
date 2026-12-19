import asyncio
import os
import uuid

os.environ.setdefault("DATABASE_URL", f"sqlite:///./data/test_ws_{uuid.uuid4().hex[:8]}.db")

from backend.database.session import init_db  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from backend.main import app  # noqa: E402
from backend.services.ws_manager import manager  # noqa: E402

init_db()
client = TestClient(app)


def test_websocket_connects_and_receives_broadcast():
    session_id = f"ws-test-{uuid.uuid4().hex[:8]}"
    with client.websocket_connect(f"/ws/sessions/{session_id}") as ws:
        asyncio.run(manager.broadcast(session_id, {"type": "track_update", "track_id": "1", "behavior": "Focused"}))
        message = ws.receive_json()
        assert message == {"type": "track_update", "track_id": "1", "behavior": "Focused"}


def test_broadcast_to_session_with_no_connection_does_not_raise():
    asyncio.run(manager.broadcast("nobody-listening", {"type": "alert"}))


def test_two_sessions_do_not_cross_talk():
    session_a = f"ws-a-{uuid.uuid4().hex[:8]}"
    session_b = f"ws-b-{uuid.uuid4().hex[:8]}"
    with client.websocket_connect(f"/ws/sessions/{session_a}") as ws_a:
        with client.websocket_connect(f"/ws/sessions/{session_b}") as ws_b:
            asyncio.run(manager.broadcast(session_a, {"session": "a"}))
            asyncio.run(manager.broadcast(session_b, {"session": "b"}))
            assert ws_a.receive_json() == {"session": "a"}
            assert ws_b.receive_json() == {"session": "b"}


def test_disconnect_removes_connection_cleanly():
    session_id = f"ws-disc-{uuid.uuid4().hex[:8]}"
    with client.websocket_connect(f"/ws/sessions/{session_id}") as ws:
        pass  # closes on context exit
    asyncio.run(manager.broadcast(session_id, {"type": "should_not_crash"}))
    assert session_id not in manager._connections or manager._connections[session_id] == []
