"""
Derives yaw/pitch-style pose features from YOLO11-Pose's 17 COCO keypoints.

This reimplements the CONCEPT described as already existing in your
prototype (`compute_pose_metrics()`, spec §7) from specification text only
— this container has no access to your actual prototype file, so this is a
clean-room reimplementation, not a copy. Treat the geometry below as a
PROPOSED heuristic; diff it against your real prototype and prefer whatever
you already validated there.

COCO-17 keypoint order (ultralytics convention):
0 nose, 1 left_eye, 2 right_eye, 3 left_ear, 4 right_ear,
5 left_shoulder, 6 right_shoulder, 7 left_elbow, 8 right_elbow,
9 left_wrist, 10 right_wrist, 11 left_hip, 12 right_hip,
13 left_knee, 14 right_knee, 15 left_ankle, 16 right_ankle
"""
from __future__ import annotations

import math
from typing import List, Optional, Tuple

from backend.inference.schemas import PoseFeatures

NOSE, L_EYE, R_EYE, L_EAR, R_EAR, L_SHOULDER, R_SHOULDER = range(7)


def _valid(pt: Tuple[float, float]) -> bool:
    return pt is not None and not (pt[0] == 0.0 and pt[1] == 0.0)


def compute_pose_features(
    keypoints_xy: Optional[List[Tuple[float, float]]],
    keypoints_confidence: Optional[List[float]] = None,
    min_keypoint_confidence: float = 0.3,
) -> PoseFeatures:
    """PROPOSED heuristic, not validated. Returns a PoseFeatures with all
    fields None if there isn't enough visible facial/shoulder geometry to
    estimate anything — never fabricate a yaw/pitch value from insufficient
    data."""
    if not keypoints_xy or len(keypoints_xy) < 7:
        return PoseFeatures()

    visible_count = sum(1 for p in keypoints_xy if _valid(p))
    avg_conf = None
    if keypoints_confidence:
        confident_vals = [c for c in keypoints_confidence if c is not None]
        avg_conf = sum(confident_vals) / len(confident_vals) if confident_vals else None

    nose, l_eye, r_eye, l_ear, r_ear, l_sh, r_sh = keypoints_xy[:7]

    yaw = None
    if _valid(l_eye) and _valid(r_eye) and _valid(nose):
        eye_mid_x = (l_eye[0] + r_eye[0]) / 2.0
        eye_span = abs(l_eye[0] - r_eye[0]) or 1.0
        # Nose offset from eye-midpoint, normalized by eye span — a crude
        # proxy for horizontal head rotation. PROPOSED, not calibrated.
        yaw = max(-90.0, min(90.0, ((nose[0] - eye_mid_x) / eye_span) * 90.0))
    elif _valid(l_ear) and _valid(r_ear):
        ear_asymmetry = l_ear[0] - r_ear[0]
        yaw = max(-90.0, min(90.0, ear_asymmetry / 4.0))

    pitch = None
    if _valid(nose) and _valid(l_sh) and _valid(r_sh):
        shoulder_mid_y = (l_sh[1] + r_sh[1]) / 2.0
        shoulder_span = abs(l_sh[0] - r_sh[0]) or 1.0
        pitch = max(-90.0, min(90.0, ((nose[1] - shoulder_mid_y) / shoulder_span) * 45.0))

    return PoseFeatures(
        yaw_deg=yaw,
        pitch_deg=pitch,
        keypoints_confidence=avg_conf,
        keypoints_visible_count=visible_count,
    )
