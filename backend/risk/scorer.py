"""
Risk Engine (spec §18-24).

Produces LOW / MEDIUM / HIGH / CRITICAL / UNCERTAIN from a BehaviorPattern,
never a "cheating" verdict. Combines: persistence, occurrence count, object
evidence, and session mode. A single model confidence value (e.g. CBA 91%)
is NEVER treated as a probability of misconduct (spec §78).
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from backend.inference.schemas import SessionMode
from backend.temporal.analyzer import BehaviorPattern


class RiskLevel(str, Enum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"
    UNCERTAIN = "UNCERTAIN"


@dataclass
class RiskResult:
    track_id: str
    level: RiskLevel
    score: float  # 0-1 internal score, NOT a probability of misconduct
    reasons: list[str]
    mode: SessionMode


def score_pattern(
    pattern: BehaviorPattern,
    mode: SessionMode,
    threshold_medium: float,
    threshold_high: float,
    threshold_critical: float,
) -> RiskResult:
    reasons: list[str] = []

    if pattern.dominant_behavior is None:
        return RiskResult(
            track_id=pattern.track_id,
            level=RiskLevel.UNCERTAIN,
            score=0.0,
            reasons=["No observations available in current window"],
            mode=mode,
        )

    # Single-brief-behavior rule: isolated brief events cannot exceed LOW on
    # their own, regardless of mode (spec §16 is mandatory, not mode-specific).
    if pattern.is_isolated_brief:
        return RiskResult(
            track_id=pattern.track_id,
            level=RiskLevel.LOW,
            score=0.05,
            reasons=["Behavior deviation observed but isolated/brief — below persistence threshold"],
            mode=mode,
        )

    score = 0.0

    # Persistence contribution (capped)
    persistence_component = min(pattern.total_persistence_seconds / 30.0, 0.4)
    score += persistence_component
    if persistence_component > 0:
        reasons.append(f"Sustained deviation totaling {pattern.total_persistence_seconds:.1f}s in window")

    # Repetition contribution (capped)
    occurrence_component = min(pattern.occurrences / 10.0, 0.25)
    score += occurrence_component
    if pattern.occurrences > 0:
        reasons.append(f"{pattern.occurrences} repeated deviation occurrence(s)")

    # Object evidence contribution — only meaningful in EXAM_MODE (spec §23)
    if pattern.has_object_evidence and mode == SessionMode.EXAM_MODE:
        object_component = 0.25 if "mobile_phone" in pattern.object_classes_seen else 0.1
        score += object_component
        reasons.append(f"Object evidence associated with track: {', '.join(pattern.object_classes_seen)}")
    elif pattern.has_object_evidence:
        reasons.append(
            f"Object evidence present ({', '.join(pattern.object_classes_seen)}) but session is not in exam mode"
        )

    # Mode multiplier — exam mode reasons more strictly (PROPOSED, spec §22)
    if mode == SessionMode.EXAM_MODE:
        score = min(score * 1.15, 1.0)

    score = max(0.0, min(score, 1.0))

    if score >= threshold_critical:
        level = RiskLevel.CRITICAL
    elif score >= threshold_high:
        level = RiskLevel.HIGH
    elif score >= threshold_medium:
        level = RiskLevel.MEDIUM
    else:
        level = RiskLevel.LOW

    return RiskResult(track_id=pattern.track_id, level=level, score=score, reasons=reasons, mode=mode)
