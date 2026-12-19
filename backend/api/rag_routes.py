from __future__ import annotations

import json

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from backend.auth.dependencies import get_current_user
from backend.config.settings import settings
from backend.database.models import RiskEvent, User
from backend.database.session import get_db
from backend.rag.deterministic import build_deterministic_explanation
from backend.rag.knowledge_base.iub_policy_sources import KNOWLEDGE_BASE_SEED
from backend.rag.providers import GeminiProvider, GroqProvider, LlamaProvider, ProviderManager
from backend.risk.scorer import RiskLevel, RiskResult
from backend.inference.schemas import SessionMode

router = APIRouter(prefix="/rag", tags=["rag"])


def _build_provider_manager() -> ProviderManager:
    # LOCKED order: Gemini -> Groq -> Llama (spec §48)
    return ProviderManager(
        providers=[
            GeminiProvider(settings.gemini_api_key, settings.gemini_model),
            GroqProvider(settings.groq_api_key, settings.groq_model),
            LlamaProvider(settings.llama_base_url, settings.llama_model),
        ],
        timeout_seconds=settings.llm_timeout_seconds,
    )


# Keyword -> source_id retrieval. This is NOT embeddings-based semantic
# search (that remains genuinely unbuilt — see documentation/
# IMPLEMENTATION_STATUS.md) — it's an honest, simple keyword match over the
# real seeded knowledge base, so the RAG layer actually cites a real
# applicable policy instead of just summarizing the event with no policy
# grounding at all. Every entry it can return is real, source-scoped/status-
# labeled data from backend/rag/knowledge_base/iub_policy_sources.py.
_EXAM_MISCONDUCT_KEYWORDS = {
    "looking away", "looking-away", "turning around", "sleeping",
    "mobile_phone", "object evidence", "sustained", "repeated", "confirmed",
}


def _event_is_classroom(event: RiskEvent, reasons_text: str) -> bool:
    """Classroom or exam: the session's own mode first, the "Mode:" reason as a fallback."""
    try:
        from sqlalchemy.orm import object_session
        from backend.database.models import MonitoringSession
        db = object_session(event)
        session = db.query(MonitoringSession).filter(MonitoringSession.id == event.session_id).first() if db is not None else None
        if session is not None and session.mode:
            return session.mode == "CLASSROOM_MODE"
    except Exception:  # noqa: BLE001
        pass
    return "classroom_mode" in reasons_text


def _retrieve_relevant_policy_sources(event: RiskEvent, max_sources: int = 2) -> list[dict]:
    reasons_text = " ".join(json.loads(event.ai_reasons_json) if event.ai_reasons_json else []).lower()
    if _event_is_classroom(event, reasons_text):
        # A classroom session never inherits examination misconduct policy. A phone event gets the classroom rule only.
        if "phone" in reasons_text:
            return [doc for doc in KNOWLEDGE_BASE_SEED if doc["source_id"] == "SRC-CLASS-01"][:max_sources]
        return []
    is_exam_related = event.risk_level in ("HIGH", "CRITICAL") and any(kw in reasons_text for kw in _EXAM_MISCONDUCT_KEYWORDS)

    if not is_exam_related:
        # No applicable-policy claim without a real match — spec §17
        # "answer safety rules": say so rather than citing something
        # tangential just to have a citation.
        return []

    wanted_ids = {"SRC-IUB-02", "SRC-IUB-09"}
    matches = [doc for doc in KNOWLEDGE_BASE_SEED if doc["source_id"] in wanted_ids]
    return matches[:max_sources]


def _build_prompt(event: RiskEvent) -> str:
    reasons = json.loads(event.ai_reasons_json) if event.ai_reasons_json else []
    policy_sources = _retrieve_relevant_policy_sources(event)

    if policy_sources:
        policy_block = "\n\n".join(
            f"[{doc['source_id']} — {doc['title']} — status: {doc['status']}]\n{doc['content']}"
            for doc in policy_sources
        )
        policy_instruction = (
            "Retrieved policy context (cite these EXACTLY by source_id and status; do not invent "
            "any policy, rule, or penalty beyond what is written below):\n\n" + policy_block
        )
    else:
        policy_instruction = (
            "No specific applicable policy source was retrieved for this event. Say so plainly — "
            "do not invent an institutional rule or penalty."
        )

    return (
        "You are explaining a classroom monitoring system's structured event to a teacher. "
        "You must NOT decide whether the student broke a rule, NOT invent facts, and NOT invent "
        "institutional policy or penalties beyond what is given below. The deterministic risk/event "
        "engine has ALREADY decided the risk level and evidence — you are only explaining it.\n\n"
        f"Risk level: {event.risk_level}\n"
        f"Peak score (0-1, not a probability of misconduct): {event.peak_score}\n"
        f"Duration: {event.end_video_ts - event.start_video_ts:.1f}s\n"
        f"System evidence/reasons: {'; '.join(reasons)}\n\n"
        f"{policy_instruction}\n\n"
        "Write a short structured explanation with exactly these four labeled parts:\n"
        "1. Evidence: what the system actually observed (from the reasons above only)\n"
        "2. Applicable policy: cite the source_id and status if one was retrieved above, or state "
        "that none was found — never fabricate one\n"
        "3. Reasoning: why this evidence, under that policy context (if any), warrants teacher attention\n"
        "4. Recommended action: a review-oriented next step for the teacher (e.g. 'review the flagged "
        "interval and confirm, dismiss, or mark for further review') — never a punitive verdict"
    )


def generate_rag_explanation(event: RiskEvent) -> str:
    """Shared explanation-generation logic, reused by both the HTTP route
    below and backend/services/pose_primary_orchestrator.py's optional
    rag_generate_fn hook — one implementation, not a parallel one. Never
    raises; falls back to the deterministic explanation on any provider
    failure (spec §50)."""
    manager = _build_provider_manager()
    prompt = _build_prompt(event)
    result = manager.generate(prompt)

    if result.status == "OK":
        return result.text

    risk = RiskResult(
        track_id=event.stable_track_id,
        level=RiskLevel(event.risk_level),
        score=event.peak_score,
        reasons=json.loads(event.ai_reasons_json) if event.ai_reasons_json else [],
        mode=SessionMode.CLASSROOM_MODE if "CLASSROOM_MODE" in (event.ai_reasons_json or "") else SessionMode.EXAM_MODE,
    )
    return build_deterministic_explanation(risk, policy_sources=_retrieve_relevant_policy_sources(event))


@router.post("/explain/{event_id}")
def explain_event(event_id: str, db: Session = Depends(get_db), current_user: User = Depends(get_current_user)):
    event = db.query(RiskEvent).filter(RiskEvent.id == event_id).first()
    if event is None:
        raise HTTPException(status_code=404, detail="Event not found")
    # Same ownership rule as the other event routes: only the teacher who owns the session may use it.
    from backend.api.event_routes import _assert_owns_event
    _assert_owns_event(db, event, current_user)

    manager = _build_provider_manager()
    prompt = _build_prompt(event)
    result = manager.generate(prompt)

    if result.status == "OK":
        explanation = result.text
        provider_used = result.final_provider
    else:
        risk = RiskResult(
            track_id=event.stable_track_id,
            level=RiskLevel(event.risk_level),
            score=event.peak_score,
            reasons=json.loads(event.ai_reasons_json) if event.ai_reasons_json else [],
            mode=SessionMode.CLASSROOM_MODE if "CLASSROOM_MODE" in (event.ai_reasons_json or "") else SessionMode.EXAM_MODE,
        )
        explanation = build_deterministic_explanation(risk, policy_sources=_retrieve_relevant_policy_sources(event))
        provider_used = None

    event.rag_explanation = explanation
    db.commit()

    return {
        "event_id": event_id,
        "explanation": explanation,
        "provider_used": provider_used,
        "status": result.status,
        "attempts": [
            {"provider": a.provider_name, "success": a.success, "reason": a.failure_reason}
            for a in result.attempts
        ],
    }
