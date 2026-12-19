"""
Unified Observation schema (spec §13).

Rule: missing data stays missing. Never fabricate identity, confidence,
gaze, or object ownership. Every optional field defaults to None and callers
must not silently substitute a default value that looks like real data.
"""
from __future__ import annotations

from enum import Enum
from typing import List, Optional

from pydantic import BaseModel, Field


class SessionMode(str, Enum):
    CLASSROOM_MODE = "CLASSROOM_MODE"
    EXAM_MODE = "EXAM_MODE"


class IdentityState(str, Enum):
    RECOGNIZED = "RECOGNIZED"
    UNKNOWN = "UNKNOWN"
    LOW_CONFIDENCE = "LOW_CONFIDENCE"
    NOT_VISIBLE = "NOT_VISIBLE"


class BehaviorLabel(str, Enum):
    """Exactly the 7 EduGuard-CBA-v1 classes. Do not add more (spec §6)."""
    LOOKING_FORWARD = "Looking_Forward"
    RAISING_HAND = "Raising_Hand"
    READING = "Reading"
    SLEEPING = "Sleeping"
    STANDING = "Standing"
    TURNING_AROUND = "Turning_Around"
    WRITING = "Writing"
    UNKNOWN = "UNKNOWN"  # CBA unavailable / low quality — never fabricated


class BoundingBox(BaseModel):
    x1: float
    y1: float
    x2: float
    y2: float


class DetectedObject(BaseModel):
    object_class: str  # one of the 20 EduGuard-OD-v1 classes
    confidence: float
    bbox: BoundingBox


class PoseFeatures(BaseModel):
    """Derived from YOLO11-Pose keypoints. All optional — absence is legitimate."""
    yaw_deg: Optional[float] = None
    pitch_deg: Optional[float] = None
    keypoints_confidence: Optional[float] = None
    keypoints_visible_count: Optional[int] = None


class Observation(BaseModel):
    """One frame-level unified observation for one tracked person."""

    timestamp: float = Field(..., description="Video-timeline seconds (frame_index / fps), NOT wall clock. See spec §15.")
    frame_index: int
    session_id: str
    track_id: Optional[str] = Field(default=None, description="None if tracking has not yet assigned an ID this frame")

    identity_state: IdentityState = IdentityState.UNKNOWN
    bounding_box: Optional[BoundingBox] = None

    behavior: BehaviorLabel = BehaviorLabel.UNKNOWN
    behavior_confidence: Optional[float] = None

    pose_features: Optional[PoseFeatures] = None

    # Behavior Fusion evidence (backend/inference/fusion.py) — additional
    # to, never a replacement for, the CBA `behavior` label above. See
    # fusion.py docstring: this never forces a false consensus.
    fusion_agreement: Optional[str] = None  # SUPPORTED|CONTRADICTED|INSUFFICIENT_EVIDENCE|NOT_DEFINED
    fused_confidence: Optional[float] = None
    pose_behavior_evidence: Optional[dict] = None  # the specific signals used (wrist/shoulder, yaw, movement, ...)

    detected_objects: List[DetectedObject] = Field(default_factory=list)

    mode: SessionMode = SessionMode.CLASSROOM_MODE

    visibility: Optional[str] = None  # e.g. "OCCLUDED", "PARTIAL", "CLEAR" — only set when actually assessed
    tracking_quality: Optional[float] = None  # 0-1, only set if the tracker reports it

    class Config:
        use_enum_values = True
