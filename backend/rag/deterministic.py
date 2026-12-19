"""
Deterministic evidence explanation — used only when every LLM provider is
unavailable. Explicitly marked LLM_UNAVAILABLE so the frontend/audit trail
never implies an LLM generated this text (spec §50).
"""
from __future__ import annotations

from typing import List, Optional

from backend.risk.scorer import RiskResult


def build_deterministic_explanation(risk: RiskResult, policy_sources: Optional[List[dict]] = None, status: str = "LLM_UNAVAILABLE") -> str:
    reasons = "; ".join(risk.reasons) if risk.reasons else "no specific reasons recorded"
    text = (
        f"[{status} — deterministic evidence summary] "
        f"The system flagged this track at risk level {risk.level.value} "
        f"(internal score {risk.score:.2f}, not a probability of misconduct) "
        f"based on: {reasons}. This is a review signal, not a confirmed finding. "
        f"Teacher review is required to determine the applicable outcome."
    )
    if policy_sources:
        citations = "; ".join(f"{doc['source_id']} ({doc['status']})" for doc in policy_sources)
        text += f" Applicable policy context retrieved: {citations}."
    else:
        text += " No specific applicable policy source was retrieved for this event."
    return text
