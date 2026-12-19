from __future__ import annotations

import time
from collections import defaultdict, deque
from threading import Lock
from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from backend.auth.dependencies import get_current_user, require_developer_or_admin
from backend.chatbot.profile import ProjectProfilePayload, profile_dict, save_profile
from backend.chatbot.service import answer_query, knowledge_status
from backend.database.models import AuditLog, User
from backend.database.session import get_db

router = APIRouter(tags=["chatbot"])
_rate_lock = Lock()
_rate_windows: dict[str, deque[float]] = defaultdict(deque)
_RATE_LIMIT = 30
_RATE_WINDOW_SECONDS = 60.0

def _check_rate_limit(key: str) -> None:
    now = time.monotonic()
    with _rate_lock:
        window = _rate_windows[key]
        while window and now - window[0] >= _RATE_WINDOW_SECONDS:
            window.popleft()
        if len(window) >= _RATE_LIMIT:
            raise HTTPException(status_code=429, detail="Chatbot rate limit exceeded; try again shortly.")
        window.append(now)

class ChatQuery(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    conversation_id: str | None = Field(default=None, max_length=120)
    page_context: str | None = Field(default=None, max_length=120)

@router.get("/chatbot/status")
def chatbot_status(user: User = Depends(get_current_user)):
    return {"status": "ready", **knowledge_status(), "scope": "eduguard_project"}

@router.post("/chatbot/query")
def chatbot_query(payload: ChatQuery, request: Request, db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    started = time.perf_counter()
    _check_rate_limit(f"user:{user.id}")
    intent = "project_query"
    try:
        response = answer_query(payload.message, profile_dict(db), payload.page_context)
    except ValueError as exc:
        db.add(AuditLog(actor_id=user.id, action="CHATBOT_QUERY_REJECTED", details_json='{"error":"validation"}')); db.commit()
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    answer_lower = response.get("answer", "").lower()
    for marker, label in (("mobile phones", "phone_detection"), ("unknown_person", "unknown_person"), ("smiling", "capability_matrix"), ("current audited run", "test_results"), ("exam mode", "exam_policy"), ("sqlalchemy", "database")):
        if marker in answer_lower:
            intent = label; break
    for source in response.get("sources", []):
        source.setdefault("topic", intent)
        source.setdefault("source_title", source.get("title", ""))
        source.setdefault("source_file", source.get("source", ""))
        source.setdefault("verified_status", "verified")
        source.setdefault("priority", 1)
    response["conversation_id"] = payload.conversation_id
    response["timing_ms"]["total_ms"] = round((time.perf_counter() - started) * 1000, 2)
    db.add(AuditLog(actor_id=user.id, action="CHATBOT_QUERY", details_json=__import__("json").dumps({"status":"success", "intent":intent, "response_time_ms":response["timing_ms"]["total_ms"], "provider":"deterministic", "fallback_used":False}))); db.commit()
    return response

@router.post("/chatbot/feedback")
def chatbot_feedback(payload: dict, db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    db.add(__import__('backend.database.models', fromlist=['AuditLog']).AuditLog(actor_id=user.id, action="CHATBOT_FEEDBACK", details_json="feedback_received")); db.commit()
    return {"status": "recorded"}

@router.get("/developer/project-profile")
def get_project_profile(db: Session = Depends(get_db), user: User = Depends(require_developer_or_admin)):
    return profile_dict(db)

@router.put("/developer/project-profile")
def put_project_profile(payload: ProjectProfilePayload, db: Session = Depends(get_db), user: User = Depends(require_developer_or_admin)):
    return save_profile(db, payload, user.id)
