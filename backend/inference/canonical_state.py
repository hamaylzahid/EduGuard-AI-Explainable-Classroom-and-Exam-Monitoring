"""
Canonical Per-Frame State schema for EduGuard AI.

Objective §5: Single authoritative state object containing all tracking,
detection, behavior, risk, and stale-detection flags for a given frame.

The monitoring table, final annotated video, replay timeline, WebSocket
messages, and saved database snapshots consume this same canonical state.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional

from backend.inference.schemas import BoundingBox, SessionMode


@dataclass
class CanonicalTrackState:
    session_id: str
    frame_index: int
    video_time: float
    student_id: str
    track_id: str
    bounding_box: BoundingBox
    tracking_confidence: float
    detection_confidence: float
    active_behaviors: str  # e.g. "Writing | Raising Hand"
    stale_detection_flags: Dict[str, bool] = field(default_factory=dict)  # {"pose_stale": bool, "od_stale": bool}
    risk_score: float = 0.0
    risk_level: str = "LOW"
    behavior_engine_version: str = "v2.0-pose-primary-extended"
    policy_mode: str = "CLASSROOM_MODE"
    secondary_behaviors: Dict[str, bool] = field(default_factory=dict)
    detected_objects: List[str] = field(default_factory=list)
    keypoints_xy: Optional[List[tuple[float, float]]] = None
    yaw_deg: Optional[float] = None

    def to_dict(self) -> dict:
        return {
            "session_id": self.session_id,
            "frame_index": self.frame_index,
            "video_time": self.video_time,
            "student_id": self.student_id,
            "track_id": self.track_id,
            "bounding_box": {
                "x1": self.bounding_box.x1,
                "y1": self.bounding_box.y1,
                "x2": self.bounding_box.x2,
                "y2": self.bounding_box.y2,
            } if self.bounding_box else None,
            "tracking_confidence": self.tracking_confidence,
            "detection_confidence": self.detection_confidence,
            "active_behaviors": self.active_behaviors,
            "stale_detection_flags": self.stale_detection_flags,
            "risk_score": self.risk_score,
            "risk_level": self.risk_level,
            "behavior_engine_version": self.behavior_engine_version,
            "policy_mode": self.policy_mode,
            "secondary_behaviors": self.secondary_behaviors,
            "detected_objects": self.detected_objects,
        }

    def to_ws_track_dict(self) -> dict:
        """Format matching the WebSocket frame_update schema for frontend consumption."""
        return {
            "track_id": self.track_id,
            "behavior": self.active_behaviors,
            "confidence": self.detection_confidence,
            "risk_level": self.risk_level,
            "risk_score": self.risk_score,
            "secondary": self.secondary_behaviors,
            "stale_flags": self.stale_detection_flags,
            "objects": self.detected_objects,
        }


@dataclass
class CanonicalFrameState:
    session_id: str
    frame_index: int
    video_time: float
    tracks: List[CanonicalTrackState] = field(default_factory=list)
    profiling_metrics: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "session_id": self.session_id,
            "frame_index": self.frame_index,
            "video_time": self.video_time,
            "tracks": [t.to_dict() for t in self.tracks],
            "profiling_metrics": self.profiling_metrics,
        }

    def to_ws_message(self) -> dict:
        return {
            "type": "frame_update",
            "frame_index": self.frame_index,
            "video_ts": self.video_time,
            "tracks": [t.to_ws_track_dict() for t in self.tracks],
        }
