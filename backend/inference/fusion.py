"""
Behavior Fusion layer.

Combines CBA's learned classification with Pose-derived geometric evidence
using BEHAVIOR-SPECIFIC rules — never a blind average of two confidence
numbers. Where Pose and CBA disagree, that disagreement is preserved as
evidence (agreement=CONTRADICTED) rather than silently forced into a false
consensus. Where there isn't a defined pose-corroboration rule for a given
behavior, or not enough keypoint data to evaluate the rule that exists,
that is also reported honestly (NOT_DEFINED / INSUFFICIENT_EVIDENCE) —
never treated as agreement.

This module does NOT change what label is reported (the CBA label remains
the reported `behavior` on the Observation) — it produces ADDITIONAL
evidence (agreement + fused_confidence + the specific signals used) for the
temporal/risk layers and for human inspection. It does not decide guilt,
and a fused_confidence is not a probability of misconduct.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, Optional

from backend.inference.pose_behavior import PoseBehaviorEvidence
from backend.inference.schemas import BehaviorLabel


class Agreement(str, Enum):
    SUPPORTED = "SUPPORTED"
    CONTRADICTED = "CONTRADICTED"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"  # rule exists but keypoint data is missing/low-quality
    NOT_DEFINED = "NOT_DEFINED"  # no pose-corroboration rule implemented yet for this behavior


@dataclass
class FusionResult:
    cba_label: BehaviorLabel
    cba_confidence: Optional[float]
    agreement: Agreement
    fused_confidence: Optional[float]
    evidence_used: Dict[str, object] = field(default_factory=dict)


# PROPOSED confidence adjustment magnitudes — not validated, tunable.
SUPPORT_BOOST = 0.05
CONTRADICTION_PENALTY_MULTIPLIER = 0.5


def _clamp01(x: float) -> float:
    return max(0.0, min(1.0, x))


def _fuse_raising_hand(cba_confidence, evidence: PoseBehaviorEvidence):
    if evidence.wrist_above_shoulder is None:
        return Agreement.INSUFFICIENT_EVIDENCE, cba_confidence, {"reason": "wrist/shoulder keypoints not both visible"}
    used = {"wrist_above_shoulder": evidence.wrist_above_shoulder}
    if evidence.wrist_above_shoulder:
        fused = _clamp01(cba_confidence + SUPPORT_BOOST) if cba_confidence is not None else None
        return Agreement.SUPPORTED, fused, used
    fused = _clamp01(cba_confidence * CONTRADICTION_PENALTY_MULTIPLIER) if cba_confidence is not None else None
    return Agreement.CONTRADICTED, fused, used


def _fuse_sleeping(cba_confidence, evidence: PoseBehaviorEvidence, head_down_threshold: float):
    if evidence.head_down_score is None:
        return Agreement.INSUFFICIENT_EVIDENCE, cba_confidence, {"reason": "insufficient keypoints for head-down estimate"}
    head_down = evidence.head_down_score >= head_down_threshold
    used = {
        "head_down_score": evidence.head_down_score,
        "head_down_threshold": head_down_threshold,
        "movement_px_per_sec": evidence.movement_px_per_sec,
        "low_movement": evidence.low_movement,
    }
    # Sleeping is supported only when head-down AND (movement unknown OR low) —
    # a head-down posture with clearly active movement contradicts Sleeping.
    if head_down and evidence.low_movement is not False:
        fused = _clamp01(cba_confidence + SUPPORT_BOOST) if cba_confidence is not None else None
        return Agreement.SUPPORTED, fused, used
    if not head_down:
        fused = _clamp01(cba_confidence * CONTRADICTION_PENALTY_MULTIPLIER) if cba_confidence is not None else None
        return Agreement.CONTRADICTED, fused, used
    # head_down True but movement data missing and not flagged low -> insufficient to call it either way beyond head angle
    return Agreement.INSUFFICIENT_EVIDENCE, cba_confidence, used


def _fuse_turning_around(cba_confidence, evidence: PoseBehaviorEvidence, yaw_threshold: float):
    if evidence.yaw_deg is None:
        return Agreement.INSUFFICIENT_EVIDENCE, cba_confidence, {"reason": "insufficient keypoints for yaw estimate"}
    used = {"yaw_deg": evidence.yaw_deg, "yaw_threshold": yaw_threshold}
    if abs(evidence.yaw_deg) >= yaw_threshold:
        fused = _clamp01(cba_confidence + SUPPORT_BOOST) if cba_confidence is not None else None
        return Agreement.SUPPORTED, fused, used
    fused = _clamp01(cba_confidence * CONTRADICTION_PENALTY_MULTIPLIER) if cba_confidence is not None else None
    return Agreement.CONTRADICTED, fused, used


def fuse_behavior(
    cba_label: BehaviorLabel,
    cba_confidence: Optional[float],
    pose_evidence: PoseBehaviorEvidence,
    head_down_threshold: float = 12.0,
    yaw_threshold: float = 20.0,
) -> FusionResult:
    """Behavior-specific fusion. Only Raising_Hand, Sleeping, and
    Turning_Around have a defined pose-corroboration rule right now
    (spec-requested examples). Every other behavior returns NOT_DEFINED —
    that is an honest statement that no rule exists yet, not a claim of
    agreement or disagreement."""

    label = cba_label if isinstance(cba_label, BehaviorLabel) else BehaviorLabel(cba_label)

    if label == BehaviorLabel.RAISING_HAND:
        agreement, fused_conf, used = _fuse_raising_hand(cba_confidence, pose_evidence)
    elif label == BehaviorLabel.SLEEPING:
        agreement, fused_conf, used = _fuse_sleeping(cba_confidence, pose_evidence, head_down_threshold)
    elif label == BehaviorLabel.TURNING_AROUND:
        agreement, fused_conf, used = _fuse_turning_around(cba_confidence, pose_evidence, yaw_threshold)
    else:
        agreement, fused_conf, used = Agreement.NOT_DEFINED, cba_confidence, {
            "reason": f"no pose-corroboration rule implemented for {label.value} yet"
        }

    return FusionResult(
        cba_label=label,
        cba_confidence=cba_confidence,
        agreement=agreement,
        fused_confidence=fused_conf,
        evidence_used=used,
    )
