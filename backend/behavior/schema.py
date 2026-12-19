"""
Pose-primary behavior schema.

This is the data layer for the NEW Pose-primary architecture (separate from
backend/inference/pose_behavior.py + fusion.py, which remain unchanged and
continue to serve the CBA-corroboration use case). Here, Pose is primary;
CBA is optional supplementary evidence recorded alongside, never forcing
consensus (per the architecture direction: preserve disagreement).

Only the three behaviors actually validated in the real-video baseline test
are implemented as pose-primary decisions: FOCUSED, WRITING, LOOKING_AWAY.
Sleeping / Raising_Hand / Standing / Turning_Around are NOT implemented as
pose-primary labels here — inventing thresholds for them without the same
kind of real-video baseline evidence would be exactly the kind of
unvalidated fabrication this project has been explicitly trying to avoid.
CBA can still supply those labels supplementarily (existing behavior,
unchanged) until a Pose-primary rule for them is developed and validated
the same way FOCUSED/WRITING/LOOKING_AWAY were.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, Optional


class PoseBehaviorLabel(str, Enum):
    FOCUSED = "Focused"
    WRITING = "Writing"
    LOOKING_AWAY = "Looking Away"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"  # never fabricated — required keypoints missing/low quality


# ---------------------------------------------------------------------------
# CENTRALIZED BEHAVIOR COMPATIBILITY & PRECEDENCE POLICY
# ---------------------------------------------------------------------------
PRIMARY_BEHAVIORS = {
    "Focused",
    "Writing",
    "Looking Away",
    "Turning Around",
    "Sleeping",
    "Reading",
    "Standing",
    "insufficient_evidence",
    "Insufficient Evidence",
}

SECONDARY_BEHAVIORS = {
    "Raising Hand",
    "Using Mobile Phone",
    "Mobile Phone",
    "Using Laptop",
    "Laptop",
    "Using Earphones",
    "Peer Interaction",
    "Possible Peer Interaction",
    "Group Interaction",
    "Handling Object",
}

INCOMPATIBLE_PRIMARY_PAIRS = {
    ("Writing", "Turning Around"),
    ("Turning Around", "Writing"),
    ("Writing", "Sleeping"),
    ("Sleeping", "Writing"),
    ("Writing", "Reading"),
    ("Reading", "Writing"),
    ("Focused", "Sleeping"),
    ("Sleeping", "Focused"),
    ("Focused", "Turning Around"),
    ("Turning Around", "Focused"),
    ("Focused", "Looking Away"),
    ("Looking Away", "Focused"),
    ("Writing", "Looking Away"),
    ("Looking Away", "Writing"),
    ("Looking Away", "Turning Around"),
    ("Turning Around", "Looking Away"),
}


@dataclass
class PosePrimaryConfig:
    """Every value here matches the documented working baseline (real-video
    validated) unless explicitly marked otherwise. These are still
    PROPOSED/baseline values, not mathematically proven universal
    thresholds — see spec §7 of the architecture direction. Configurable,
    never hard-coded downstream."""

    person_confidence: float = 0.45
    keypoint_confidence: float = 0.35

    yaw_threshold_deg: float = 15.0
    yaw_persistence_frames: int = 5  # short-window smoothing before a frame counts as "confirmed sideways"

    head_down_delta: float = 0.10  # normalized (÷ shoulder_width) drop from the upright reference

    wrist_movement_threshold: float = 0.025  # normalized displacement per frame
    wrist_active_ratio_threshold: float = 0.20
    wrist_history_len: int = 15

    label_history_len: int = 7
    min_behavior_persistence_frames: int = 3  # default enter AND release persistence (symmetric unless overridden)

    # NOT part of the original documented baseline — an explicitly optional,
    # off-by-default improvement per architecture-direction §11 ("consider
    # ... robust percentile instead of one extreme frame ... but do not
    # change this blindly. Test first."). Default preserves the exact
    # baseline behavior (running max).
    upright_reference_use_percentile: bool = False
    upright_reference_percentile: float = 95.0
    upright_reference_min_warmup_frames: int = 5

    # Combine eligible hands independently: any hand (max) or all hands.
    wrist_activity_combination: str = "max"  # "max" (any eligible hand) | "all" (all eligible hands)

    # Off by default (video analysis is unchanged). When on, the face-based head-turn angle is used as well as the
    # shoulder-based one and the larger of the two counts. Used by the live camera, where the shoulders are often
    # out of frame or the person turns only their head.
    head_yaw_assist: bool = False


    def __post_init__(self):
        if self.wrist_activity_combination not in {"max", "all"}:
            raise ValueError("wrist_activity_combination must be max or all; average was never implemented")
        for name in ("yaw_persistence_frames", "wrist_history_len", "label_history_len",
                     "min_behavior_persistence_frames", "upright_reference_min_warmup_frames"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive")
        for name in ("person_confidence", "keypoint_confidence", "wrist_active_ratio_threshold"):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"{name} must be between 0 and 1")
        if not 0 < self.yaw_threshold_deg < 90 or self.head_down_delta <= 0 or self.wrist_movement_threshold <= 0:
            raise ValueError("Pose geometry thresholds must be positive and yaw below 90 degrees")
        if not 0 <= self.upright_reference_percentile <= 100:
            raise ValueError("upright_reference_percentile must be between 0 and 100")


@dataclass
class FrameEvidence:
    """Rich internal diagnostic record for ONE track on ONE frame — matches
    architecture-direction §6's required field list. The production video
    NEVER shows any of this; it only shows stable_label (see
    scripts/run_pose_primary.py)."""

    frame_index: int
    timestamp: float
    track_id: str
    detection_confidence: Optional[float] = None

    raw_yaw_deg: Optional[float] = None
    smoothed_yaw_deg: Optional[float] = None
    sideways_confirmed: Optional[bool] = None

    head_height: Optional[float] = None
    upright_reference: Optional[float] = None
    head_down_amount: Optional[float] = None
    head_down: Optional[bool] = None

    left_wrist_norm: Optional[tuple] = None
    right_wrist_norm: Optional[tuple] = None
    left_wrist_movement: Optional[float] = None
    right_wrist_movement: Optional[float] = None
    left_wrist_active_ratio: Optional[float] = None
    right_wrist_active_ratio: Optional[float] = None
    writing_evidence: Optional[bool] = None
    looking_away_evidence: Optional[bool] = None

    candidate_label: PoseBehaviorLabel = PoseBehaviorLabel.INSUFFICIENT_EVIDENCE
    stable_label: PoseBehaviorLabel = PoseBehaviorLabel.INSUFFICIENT_EVIDENCE
    persistence_count: int = 0

    keypoint_confidence: Optional[float] = None
    insufficient_evidence_reason: Optional[str] = None

    # Supplementary CBA evidence — optional, never forces the pose-primary
    # label. Populated only when the caller supplies a CBA prediction.
    cba_behavior: Optional[str] = None
    cba_confidence: Optional[float] = None
    agreement: Optional[bool] = None  # stable_label vs cba_behavior semantic match; None if CBA not supplied

    def as_dict(self) -> Dict:
        d = dict(self.__dict__)
        d["candidate_label"] = self.candidate_label.value
        d["stable_label"] = self.stable_label.value
        return d
