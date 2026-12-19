"""
Pose geometry functions matching the documented, real-video-validated
baseline formulas exactly (architecture-direction §3). These are
normalized image-space directional proxies, NOT camera-space head-pose
estimation — documented as such, never overclaimed.

Every function returns None (never a fabricated 0.0 or guessed value) when
required keypoints are missing, invalid, or the geometry is degenerate
(e.g. zero shoulder width) — architecture-direction §13.
"""
from __future__ import annotations

import math
from typing import List, Optional, Tuple

NOSE, L_EYE, R_EYE, L_EAR, R_EAR = 0, 1, 2, 3, 4
L_SHOULDER, R_SHOULDER = 5, 6
L_ELBOW, R_ELBOW = 7, 8
L_WRIST, R_WRIST = 9, 10
L_HIP, R_HIP = 11, 12
L_KNEE, R_KNEE, L_ANKLE, R_ANKLE = 13, 14, 15, 16

Point = Tuple[float, float]


def _valid(pt: Optional[Point]) -> bool:
    return pt is not None and math.isfinite(pt[0]) and math.isfinite(pt[1]) and not (pt[0] == 0.0 and pt[1] == 0.0)


def _kp_confident(confidences: Optional[List[float]], index: int, min_confidence: float) -> bool:
    if confidences is None:
        return True  # no confidence data supplied — don't block on it, but coordinate validity still gates
    if index >= len(confidences) or confidences[index] is None:
        return False
    return math.isfinite(confidences[index]) and confidences[index] >= min_confidence


def _shoulder_geometry(keypoints_xy: List[Point], keypoints_confidence: Optional[List[float]], min_kp_conf: float):
    """Returns (shoulder_center, shoulder_width) or (None, None) if the
    required shoulder keypoints aren't usable."""
    if keypoints_xy is None or len(keypoints_xy) <= R_SHOULDER:
        return None, None
    l_sh, r_sh = keypoints_xy[L_SHOULDER], keypoints_xy[R_SHOULDER]
    if not (_valid(l_sh) and _valid(r_sh)):
        return None, None
    if not (_kp_confident(keypoints_confidence, L_SHOULDER, min_kp_conf) and _kp_confident(keypoints_confidence, R_SHOULDER, min_kp_conf)):
        return None, None
    width = math.hypot(l_sh[0] - r_sh[0], l_sh[1] - r_sh[1])
    if width <= 1e-6:
        return None, None  # degenerate geometry — never divide by ~0
    center = ((l_sh[0] + r_sh[0]) / 2.0, (l_sh[1] + r_sh[1]) / 2.0)
    return center, width


def compute_yaw(
    keypoints_xy: Optional[List[Point]],
    keypoints_confidence: Optional[List[float]] = None,
    min_kp_conf: float = 0.35,
) -> Optional[float]:
    """yaw_deg = degrees(atan((nose_x - shoulder_center_x) / shoulder_width))
    Requires nose + both shoulders, valid and confident."""
    center, width = _shoulder_geometry(keypoints_xy, keypoints_confidence, min_kp_conf)
    if center is None:
        return None
    nose = keypoints_xy[NOSE] if len(keypoints_xy) > NOSE else None
    if not _valid(nose) or not _kp_confident(keypoints_confidence, NOSE, min_kp_conf):
        return None
    yaw_ratio = (nose[0] - center[0]) / width
    return math.degrees(math.atan(yaw_ratio))


def compute_head_yaw(
    keypoints_xy: Optional[List[Point]],
    keypoints_confidence: Optional[List[float]] = None,
    min_kp_conf: float = 0.35,
) -> Optional[float]:
    """Head-turn proxy from the FACE only: how far the nose sits from the midpoint of the two eyes, relative to the
    eye distance. Frontal face is about 0; as the head turns the nose slides toward one eye and the eyes move closer
    together, so the value grows. Needs nose + both eyes (no shoulders), so it still works in a close webcam view
    where the shoulders are cut off or the head turns while the body stays still."""
    if keypoints_xy is None or len(keypoints_xy) <= R_EYE:
        return None
    nose, l_eye, r_eye = keypoints_xy[NOSE], keypoints_xy[L_EYE], keypoints_xy[R_EYE]
    if not (_valid(nose) and _valid(l_eye) and _valid(r_eye)):
        return None
    if not all(_kp_confident(keypoints_confidence, i, min_kp_conf) for i in (NOSE, L_EYE, R_EYE)):
        return None
    eye_dist = abs(l_eye[0] - r_eye[0])
    if eye_dist <= 1e-6:
        return None
    ratio = (nose[0] - (l_eye[0] + r_eye[0]) / 2.0) / eye_dist
    return math.degrees(math.atan(ratio))


def compute_turn_yaw(
    keypoints_xy: Optional[List[Point]],
    keypoints_confidence: Optional[List[float]] = None,
) -> Optional[float]:
    """Large head/body turns that the eye-ratio cannot see (live camera only):
    * facing away - both shoulders clearly visible but nose and both eyes hidden -> 85 degrees
    * side profile - one eye clearly visible, the other hidden, nose visible -> 55 degrees
    Returns None when neither pattern is present."""
    if keypoints_xy is None or keypoints_confidence is None or len(keypoints_xy) <= R_SHOULDER:
        return None
    conf = keypoints_confidence
    shoulders_ok = (_valid(keypoints_xy[L_SHOULDER]) and _valid(keypoints_xy[R_SHOULDER])
                    and conf[L_SHOULDER] >= 0.5 and conf[R_SHOULDER] >= 0.5)
    n, le, re = conf[NOSE], conf[L_EYE], conf[R_EYE]
    if shoulders_ok and n < 0.45 and le < 0.45 and re < 0.45:
        return 85.0
    if n >= 0.40 and max(le, re) >= 0.5 and min(le, re) < 0.30:
        return 55.0
    return None


def compute_wrist_raised_live(
    keypoints_xy: Optional[List[Point]],
    keypoints_confidence: Optional[List[float]] = None,
    min_wrist_conf: float = 0.25,
    min_ref_conf: float = 0.35,
) -> Tuple[Optional[bool], Optional[bool]]:
    """Live-camera version of 'hand raised': a wrist is raised when it is above a shoulder, or - when the shoulders
    are out of frame - above the chin. So a hand at the chin, above the shoulder or above the head all count."""
    if keypoints_xy is None or len(keypoints_xy) <= R_WRIST:
        return None, None
    kc = keypoints_confidence

    def ok(i, thr):
        return _valid(keypoints_xy[i]) and _kp_confident(kc, i, thr)

    chin_y = None
    if ok(NOSE, min_ref_conf) and ok(L_EYE, min_ref_conf) and ok(R_EYE, min_ref_conf):
        le, re = keypoints_xy[L_EYE], keypoints_xy[R_EYE]
        eye_dist = math.hypot(le[0] - re[0], le[1] - re[1])
        if eye_dist > 1e-6:
            chin_y = keypoints_xy[NOSE][1] + 1.6 * eye_dist

    def raised(wrist_i, shoulder_i, other_i):
        if not ok(wrist_i, min_wrist_conf):
            return None
        wy = keypoints_xy[wrist_i][1]
        for s in (shoulder_i, other_i):
            if ok(s, min_ref_conf):
                return wy < keypoints_xy[s][1]
        return (wy < chin_y) if chin_y is not None else None

    return raised(L_WRIST, L_SHOULDER, R_SHOULDER), raised(R_WRIST, R_SHOULDER, L_SHOULDER)


def compute_head_vertical_position(
    keypoints_xy: Optional[List[Point]],
    keypoints_confidence: Optional[List[float]] = None,
    min_kp_conf: float = 0.35,
) -> Optional[float]:
    """head_height = (shoulder_center_y - nose_y) / shoulder_width
    Higher = nose farther above shoulders (more upright).
    Requires nose + both shoulders, valid and confident."""
    center, width = _shoulder_geometry(keypoints_xy, keypoints_confidence, min_kp_conf)
    if center is None:
        return None
    nose = keypoints_xy[NOSE] if len(keypoints_xy) > NOSE else None
    if not _valid(nose) or not _kp_confident(keypoints_confidence, NOSE, min_kp_conf):
        return None
    return (center[1] - nose[1]) / width


def compute_wrist_positions(
    keypoints_xy: Optional[List[Point]],
    keypoints_confidence: Optional[List[float]] = None,
    min_kp_conf: float = 0.35,
) -> Tuple[Optional[Point], Optional[Point]]:
    """Returns (left_wrist_normalized, right_wrist_normalized) relative to
    shoulder center / shoulder width. Either element is None if that
    specific wrist keypoint isn't usable — missing wrist is NEVER treated
    as "wrist at rest"; it's treated as no evidence for that wrist
    (architecture-direction §14)."""
    center, width = _shoulder_geometry(keypoints_xy, keypoints_confidence, min_kp_conf)
    if center is None:
        return None, None

    def _norm(idx: int) -> Optional[Point]:
        if keypoints_xy is None or len(keypoints_xy) <= idx:
            return None
        pt = keypoints_xy[idx]
        if not _valid(pt) or not _kp_confident(keypoints_confidence, idx, min_kp_conf):
            return None
        return ((pt[0] - center[0]) / width, (pt[1] - center[1]) / width)

    return _norm(L_WRIST), _norm(R_WRIST)


def wrist_displacement(prev: Optional[Point], cur: Optional[Point]) -> Optional[float]:
    """Normalized frame-to-frame displacement for one wrist. None if either
    sample is missing — a gap in wrist visibility is NOT zero movement."""
    if prev is None or cur is None:
        return None
    return math.hypot(cur[0] - prev[0], cur[1] - prev[1])


def compute_wrist_raised(
    keypoints_xy: Optional[List[Point]],
    keypoints_confidence: Optional[List[float]] = None,
    min_kp_conf: float = 0.35,
) -> Tuple[Optional[bool], Optional[bool]]:
    """Returns (left_raised, right_raised). Raised = wrist keypoint's
    image-y is above (numerically less than) the same-side shoulder's
    image-y — a real, direct geometric comparison, no derived/normalized
    ratio needed since both points are compared in the same raw image
    coordinate space. Either element is None (never fabricated) if that
    wrist or the same-side shoulder isn't usable this frame — a missing
    wrist is never treated as "not raised", it's treated as no evidence."""
    if keypoints_xy is None or len(keypoints_xy) <= R_SHOULDER:
        return None, None

    def _raised(wrist_idx: int, shoulder_idx: int) -> Optional[bool]:
        if len(keypoints_xy) <= wrist_idx:
            return None
        wrist, shoulder = keypoints_xy[wrist_idx], keypoints_xy[shoulder_idx]
        if not (_valid(wrist) and _valid(shoulder)):
            return None
        if not (_kp_confident(keypoints_confidence, wrist_idx, min_kp_conf)
                and _kp_confident(keypoints_confidence, shoulder_idx, min_kp_conf)):
            return None
        return wrist[1] < shoulder[1]  # smaller image-y = higher up = raised

    return _raised(L_WRIST, L_SHOULDER), _raised(R_WRIST, R_SHOULDER)


def compute_torso_vertical_span(
    keypoints_xy: Optional[List[Point]],
    keypoints_confidence: Optional[List[float]] = None,
    min_kp_conf: float = 0.35,
) -> Optional[float]:
    """Legacy normalized torso span for diagnostics only.

    Standing uses the COCO-17 hip/knee/ankle geometry in compute_standing.
    A shortened torso alone cannot distinguish standing from bending.
    """
    if keypoints_xy is None or len(keypoints_xy) <= R_HIP:
        return None
    l_sh, r_sh = keypoints_xy[L_SHOULDER], keypoints_xy[R_SHOULDER]
    l_hip, r_hip = keypoints_xy[L_HIP], keypoints_xy[R_HIP]
    if not (_valid(l_sh) and _valid(r_sh) and _valid(l_hip) and _valid(r_hip)):
        return None
    if not all(_kp_confident(keypoints_confidence, i, min_kp_conf) for i in (L_SHOULDER, R_SHOULDER, L_HIP, R_HIP)):
        return None
    shoulder_width = math.hypot(l_sh[0] - r_sh[0], l_sh[1] - r_sh[1])
    if shoulder_width <= 1e-6:
        return None
    shoulder_center_y = (l_sh[1] + r_sh[1]) / 2.0
    hip_center_y = (l_hip[1] + r_hip[1]) / 2.0
    return (hip_center_y - shoulder_center_y) / shoulder_width


def compute_standing(keypoints_xy, keypoints_confidence=None, min_kp_conf=0.35,
                     knee_angle_min=160.0, vertical_ratio_min=0.75):
    """Conservative standing proxy: both visible legs extended and vertical.

    COCO-17 includes knees/ankles. Without both legs, return unknown rather
    than interpreting torso shortening (e.g. bending) as standing.
    Thresholds need camera-specific validation; this is not a 3D posture model.
    """
    if keypoints_xy is None or len(keypoints_xy) < 17:
        return None
    results = []
    for hip, knee, ankle in ((11, 13, 15), (12, 14, 16)):
        if not all(_valid(keypoints_xy[i]) and _kp_confident(keypoints_confidence, i, min_kp_conf)
                   for i in (hip, knee, ankle)):
            return None
        h, k, a = (keypoints_xy[i] for i in (hip, knee, ankle))
        u, v = (h[0]-k[0], h[1]-k[1]), (a[0]-k[0], a[1]-k[1])
        upper, lower = math.hypot(*u), math.hypot(*v)
        if min(upper, lower) <= 1e-6:
            return None
        angle = math.degrees(math.acos(max(-1.0, min(1.0,
            (u[0]*v[0] + u[1]*v[1]) / (upper*lower)))))
        vertical = (a[1] - h[1]) / (upper + lower)
        results.append(angle >= knee_angle_min and vertical >= vertical_ratio_min)
    return all(results)
