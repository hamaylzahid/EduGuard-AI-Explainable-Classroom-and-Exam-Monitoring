from __future__ import annotations

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from backend.auth.security import decode_access_token
from backend.database.models import MonitoringSession
from backend.database.session import SessionLocal
from backend.services.ws_manager import manager

router = APIRouter(tags=["websocket"])


def _authorised(token: str | None, session_id: str) -> bool:
    """The socket carries live classroom data, so it needs the same login as the REST API and the
    session must belong to the signed-in teacher."""
    user_id = decode_access_token(token) if token else None
    if not user_id:
        return False
    db = SessionLocal()
    try:
        session = db.query(MonitoringSession).filter(MonitoringSession.id == session_id).first()
        return session is not None and session.teacher_id == user_id
    finally:
        db.close()


@router.websocket("/ws/sessions/{session_id}")
async def session_updates(websocket: WebSocket, session_id: str, token: str | None = None):
    """Live updates for one processing session: track/behavior/risk state and alerts, pushed as they are
    produced. Requires ``?token=<access token>`` of the session owner; anything else is refused before the
    connection is accepted (close code 4401)."""
    if not _authorised(token, session_id):
        await websocket.close(code=4401)
        return
    await manager.connect(session_id, websocket)
    try:
        while True:
            # We don't expect the client to send anything meaningful; this
            # just keeps the connection open and detects disconnects.
            await websocket.receive_text()
    except WebSocketDisconnect:
        manager.disconnect(session_id, websocket)
