"""Secondary pose/object signals; heuristic thresholds require footage validation.
Playing and chatting are not directly observable: expose handling/interaction evidence.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from backend.behavior.geometry import compute_standing, compute_wrist_raised, compute_wrist_raised_live
from backend.behavior.schema import FrameEvidence, PoseBehaviorLabel


@dataclass
class ExtendedRuleConfig:
    """Every threshold here is PROVISIONAL — chosen to be a defensible,
    conservative starting point given real available evidence, NOT
    validated against real classroom/exam footage yet (same standing
    caveat as every other threshold in this codebase — see
    backend/config/settings.py's own header). Configure through EXTENDED_BEHAVIOR JSON in .env after footage validation."""
    raise_hand_persistence_frames: int = 2
    standing_persistence_frames: int = 8
    standing_knee_angle_min: float = 160.0
    standing_vertical_ratio_min: float = 0.75
    primary_yaw_threshold_deg: float = 15.0
    turning_yaw_multiplier: float = 1.6  # relative to pose_primary's own yaw_threshold_deg — Turning_Around must be a STRONGER deviation than Looking_Away, never the same threshold
    turning_persistence_frames: int = 10  # longer than looking-away's own persistence — see architecture note above
    sleeping_persistence_frames: int = 20  # deliberately long — sleeping must never fire from a brief head-down moment
    sleeping_wrist_activity_ceiling: float = 0.05  # both wrists' active_ratio must be at/below this (near-zero movement)
    reading_persistence_frames: int = 6
    phone_usage_persistence_frames: int = 5
    phone_proximity_px_ratio: float = 1.4  # wrist-to-phone-bbox distance, as a multiple of the phone bbox's own diagonal, to count as "near"
    laptop_usage_persistence_frames: int = 6
    laptop_proximity_px_ratio: float = 1.6
    object_interaction_persistence_frames: int = 4
    object_interaction_proximity_ratio: float = 1.4
    interaction_persistence_frames: int = 8
    interaction_max_distance_px: float = 260.0  # bbox-center-to-bbox-center distance ceiling for two people to be considered "near"
    min_keypoint_mean_confidence: float = 0.35  # below this average, the frame is flagged insufficient_evidence for extended rules


    def __post_init__(self):
        for name, value in vars(self).items():
            if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
            if name.endswith("_frames") and (not isinstance(value, int) or isinstance(value, bool)):
                raise ValueError(f"{name} must be an integer")
        if self.turning_yaw_multiplier <= 1 or self.primary_yaw_threshold_deg * self.turning_yaw_multiplier >= 90:
            raise ValueError("Turning threshold must exceed Looking Away and remain below 90 degrees")
        if not 0 < self.standing_knee_angle_min <= 180 or not 0 < self.standing_vertical_ratio_min <= 1:
            raise ValueError("Invalid standing geometry thresholds")
        if self.sleeping_wrist_activity_ceiling > 1 or self.min_keypoint_mean_confidence > 1:
            raise ValueError("Activity/confidence ratios cannot exceed 1")


@dataclass
class SecondaryBehaviors:
    """Independent, non-mutually-exclusive dimensions for one track on one
    frame — several can be True at once (e.g. Writing AND Phone_Present),
    matching the product requirement that a student is not forced into a
    single label. Every field defaults to False/None (never guessed);
    `reasons` carries a short human-readable trace of what fired, for the
    explainability requirement."""
    raising_hand: bool = False
    standing: bool = False
    turning_around: bool = False
    sleeping: bool = False
    reading: bool = False
    mobile_phone_detected: bool = False
    using_mobile_phone: bool = False
    laptop_present: bool = False
    using_laptop: bool = False
    earphones_present: bool = False
    object_interaction: bool = False  # any OTHER associated object (pen, calculator, water_bottle, etc.) near a wrist — the honest, non-fabricated stand-in for "playing"/general object handling the spec explicitly asked for instead of a fake Playing detector
    peer_interaction: bool = False
    group_interaction: bool = False
    insufficient_evidence: bool = False
    reasons: List[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "raising_hand": self.raising_hand, "standing": self.standing,
            "turning_around": self.turning_around, "sleeping": self.sleeping,
            "reading": self.reading, "mobile_phone_detected": self.mobile_phone_detected,
            "using_mobile_phone": self.using_mobile_phone, "laptop_present": self.laptop_present,
            "using_laptop": self.using_laptop, "earphones_present": self.earphones_present,
            "object_interaction": self.object_interaction,
            "peer_interaction": self.peer_interaction, "group_interaction": self.group_interaction,
            "insufficient_evidence": self.insufficient_evidence, "reasons": self.reasons,
        }


@dataclass
class _TrackExtendedState:
    raise_hand_count: int = 0
    standing_count: int = 0
    turning_count: int = 0
    sleeping_count: int = 0
    reading_count: int = 0
    phone_usage_count: int = 0
    laptop_usage_count: int = 0
    object_interaction_count: int = 0
    interaction_partners: Dict[str, int] = field(default_factory=dict)  # other track_id -> consecutive-frame count


def _bbox_center(bbox) -> Tuple[float, float]:
    return ((bbox.x1 + bbox.x2) / 2.0, (bbox.y1 + bbox.y2) / 2.0)


def _bbox_diagonal(bbox) -> float:
    return math.hypot(bbox.x2 - bbox.x1, bbox.y2 - bbox.y1)


def _point_to_bbox_distance(point: Tuple[float, float], bbox) -> float:
    """Distance from a point to the nearest edge of a bbox (0 if the point
    is inside it) — a real geometric proximity measure, not a fabricated
    "close enough" guess."""
    px, py = point
    dx = max(bbox.x1 - px, 0, px - bbox.x2)
    dy = max(bbox.y1 - py, 0, py - bbox.y2)
    return math.hypot(dx, dy)


STANDALONE_HANDHELD_OBJECT_CLASSES = {
    # The 20 EduGuard-OD-v1 classes, minus mobile_phone/laptop/earphones
    # (which have their own dedicated present/usage rules above) and minus
    # book/lecture_notes (already feed the Reading rule) — everything left
    # is a real, detectable object with no reliable way for THIS system's
    # evidence to distinguish "playing with it" from ordinary use, so it's
    # surfaced honestly as generic object interaction rather than a
    # fabricated "Playing" label (per the explicit product requirement).
    "calculator", "bag", "pencil", "charging_cable", "glasses", "keyboard",
    "markers", "mouse", "pc", "pen", "screen", "student_id_card", "wallet",
    "watch", "water_bottle",
}


class ExtendedBehaviorEngine:
    """One instance per session, mirroring PosePrimaryBehaviorEngine's own
    lifecycle — but entirely separate internal state (backend/services/
    pose_primary_orchestrator.py holds one of each, never shares state
    between them)."""

    def __init__(self, config: Optional[ExtendedRuleConfig] = None):
        self.config = config or ExtendedRuleConfig()
        self._tracks: Dict[str, _TrackExtendedState] = {}

    def _state(self, track_id: str) -> _TrackExtendedState:
        if track_id not in self._tracks:
            self._tracks[track_id] = _TrackExtendedState()
        return self._tracks[track_id]

    def process_track(
        self,
        track_id: str,
        evidence: FrameEvidence,
        keypoints_xy,
        keypoints_confidence,
        associated_objects: List,  # List[DetectedObject] for this track, from association.py — already resolved, no re-association here
        objects_fresh: bool = True,
    ) -> SecondaryBehaviors:
        cfg = self.config
        state = self._state(track_id)
        result = SecondaryBehaviors()

        # Missing head geometry must not reuse a previously stable label.
        if evidence.raw_yaw_deg is None and evidence.head_height is None:
            result.insufficient_evidence = True
            result.reasons.append("pose-primary engine reported INSUFFICIENT_EVIDENCE for this frame (missing/unusable keypoints)")
        if keypoints_confidence:
            known = [c for c in keypoints_confidence if c is not None]
            if known and (sum(known) / len(known)) < cfg.min_keypoint_mean_confidence:
                result.insufficient_evidence = True
                result.reasons.append(
                    f"mean keypoint confidence {sum(known)/len(known):.2f} below {cfg.min_keypoint_mean_confidence}"
                )

        # Each independent rule checks its own keypoints. Missing head geometry
        # must not prevent a visible raised hand, leg posture, or phone presence.
        # Head-dependent signals below are unavailable, so their counters reset.
        if evidence.raw_yaw_deg is None and evidence.head_height is None:
            from dataclasses import replace
            evidence = replace(evidence, head_down=None, writing_evidence=None,
                               left_wrist_active_ratio=None, right_wrist_active_ratio=None)

        # --- RAISING_HAND: left_wrist_y < left_shoulder_y OR right_wrist_y
        # < right_shoulder_y, with temporal persistence (never a single frame).
        if getattr(self, "live_assist", False):   # live camera only: hand at chin / above shoulder / above head all count
            left_raised, right_raised = compute_wrist_raised_live(keypoints_xy, keypoints_confidence)
        else:
            left_raised, right_raised = compute_wrist_raised(keypoints_xy, keypoints_confidence)
        any_raised = bool(left_raised) or bool(right_raised)
        if left_raised is None and right_raised is None:
            state.raise_hand_count = 0  # no evidence either way this frame — don't count it as "not raised"
        elif any_raised:
            state.raise_hand_count += 1
        else:
            state.raise_hand_count = 0
        if state.raise_hand_count >= cfg.raise_hand_persistence_frames:
            result.raising_hand = True
            result.reasons.append(f"wrist raised above shoulder for {state.raise_hand_count} consecutive frames")

        standing = compute_standing(
            keypoints_xy, keypoints_confidence,
            knee_angle_min=cfg.standing_knee_angle_min,
            vertical_ratio_min=cfg.standing_vertical_ratio_min,
        )
        state.standing_count = state.standing_count + 1 if standing is True else 0
        if state.standing_count >= cfg.standing_persistence_frames:
            result.standing = True
            result.reasons.append("Both visible legs extended and vertical, sustained")

        # --- TURNING_AROUND: same yaw signal Looking_Away uses, but a
        # STRONGER deviation held LONGER — never the same threshold as
        # Looking_Away, per explicit requirement that this be a visibly
        # stronger/more sustained deviation.
        yaw = evidence.raw_yaw_deg
        if yaw is not None and math.isfinite(yaw):
            strong = abs(yaw) >= (cfg.turning_yaw_multiplier * cfg.primary_yaw_threshold_deg) 
            if strong:
                state.turning_count += 1
            else:
                state.turning_count = 0
        else:
            state.turning_count = 0
        if state.turning_count >= cfg.turning_persistence_frames:
            result.turning_around = True
            result.reasons.append(f"yaw {yaw:.1f} deg sustained beyond Looking_Away's own threshold for {state.turning_count} frames")

        # --- SLEEPING: head-down AND both wrists essentially motionless,
        # sustained much longer than Writing's own persistence — never
        # head-down alone (that's Writing's or Reading's territory).
        left_ratio = evidence.left_wrist_active_ratio
        right_ratio = evidence.right_wrist_active_ratio
        wrists_idle = (
            (left_ratio is not None and left_ratio <= cfg.sleeping_wrist_activity_ceiling)
            and (right_ratio is not None and right_ratio <= cfg.sleeping_wrist_activity_ceiling)
        )
        if evidence.head_down and wrists_idle and not any(o.object_class in {"book", "lecture_notes", "mobile_phone", "laptop"} for o in associated_objects):
            state.sleeping_count += 1
        else:
            state.sleeping_count = 0
        if state.sleeping_count >= cfg.sleeping_persistence_frames:
            result.sleeping = True
            result.reasons.append(f"head-down with near-zero wrist activity for {state.sleeping_count} consecutive frames")
        # Live camera only: eyes measured closed for a sustained time (see services/live_tuning.EyeClosureEstimator).
        closed_s = getattr(evidence, "eyes_closed_seconds", None)
        head_turned = yaw is not None and math.isfinite(yaw) and abs(yaw) >= cfg.primary_yaw_threshold_deg
        if closed_s is not None and closed_s >= getattr(self, "live_eyes_closed_seconds", 1.0) and not head_turned:
            result.sleeping = True
            result.reasons.append(f"eyes closed for {closed_s:.1f} s")

        # --- READING: head-down + a book/notes object associated + wrist
        # activity present but NOT meeting Writing's own active threshold
        # (i.e. writing_evidence is False this frame) — distinguishes from
        # both Writing (active hands) and Sleeping (no hands, no material).
        object_classes = {o.object_class for o in associated_objects}
        has_reading_material = bool(object_classes & {"book", "lecture_notes"})
        if evidence.head_down and has_reading_material and evidence.writing_evidence is False and left_ratio is not None and right_ratio is not None:
            state.reading_count += 1
        else:
            state.reading_count = 0
        if state.reading_count >= cfg.reading_persistence_frames:
            result.reading = True
            result.reasons.append(f"head-down with {'/'.join(object_classes & {'book','lecture_notes'})} present, known non-writing wrist evidence, for {state.reading_count} frames")

        # --- MOBILE_PHONE_DETECTED / USING_MOBILE_PHONE: presence/
        # association is immediate and factual (no confirmation needed to
        # report "a phone is associated with this student"); USAGE
        # requires sustained wrist-to-phone proximity — mere desk presence
        # never promotes to usage, per explicit anti-false-positive rule.
        phone_objects = [o for o in associated_objects if o.object_class == "mobile_phone"]
        if phone_objects:
            result.mobile_phone_detected = True
            result.reasons.append("mobile_phone associated with this track (OD + nearest-track association)")
            near_wrist = any(self._object_near_a_wrist(o, keypoints_xy, keypoints_confidence, cfg.phone_proximity_px_ratio) for o in phone_objects)
            if near_wrist:
                state.phone_usage_count += int(objects_fresh)
            else:
                state.phone_usage_count = 0
        else:
            state.phone_usage_count = 0
        if state.phone_usage_count >= cfg.phone_usage_persistence_frames:
            result.using_mobile_phone = True
            result.reasons.append(f"phone within wrist proximity for {state.phone_usage_count} consecutive frames")

        # --- LAPTOP_PRESENT / USING_LAPTOP: same present-vs-usage split.
        laptop_objects = [o for o in associated_objects if o.object_class == "laptop"]
        if laptop_objects:
            result.laptop_present = True
            result.reasons.append("laptop associated with this track")
            near_wrist = any(self._object_near_a_wrist(o, keypoints_xy, keypoints_confidence, cfg.laptop_proximity_px_ratio) for o in laptop_objects)
            if near_wrist:
                state.laptop_usage_count += int(objects_fresh)
            else:
                state.laptop_usage_count = 0
        else:
            state.laptop_usage_count = 0
        if state.laptop_usage_count >= cfg.laptop_usage_persistence_frames:
            result.using_laptop = True
            result.reasons.append(f"laptop within wrist proximity for {state.laptop_usage_count} consecutive frames")

        # --- EARPHONES_PRESENT: association only — a small worn object;
        # this evidence cannot reliably distinguish "worn" from "in use"
        # the way phone/laptop proximity can, so per the requirement this
        # exposes presence only, no fabricated usage distinction.
        if any(o.object_class == "earphones" for o in associated_objects):
            result.earphones_present = True
            result.reasons.append("earphones associated with this track")

        # --- OBJECT_INTERACTION: any other real, associated object
        # (calculator, pen, water_bottle, etc.) sustained near a wrist.
        # This is the deliberate, honest substitute for a "Playing"
        # detector — the available evidence (object presence + hand
        # proximity) cannot reliably distinguish playing from ordinary
        # object handling, so this reports exactly what it can support:
        # the student is demonstrably handling something, sustained, not a
        # confident guess at intent.
        handheld_objects = [o for o in associated_objects if o.object_class in STANDALONE_HANDHELD_OBJECT_CLASSES]
        if handheld_objects and any(
            self._object_near_a_wrist(o, keypoints_xy, keypoints_confidence, cfg.object_interaction_proximity_ratio)
            for o in handheld_objects
        ):
            state.object_interaction_count += int(objects_fresh)
        else:
            state.object_interaction_count = 0
        if state.object_interaction_count >= cfg.object_interaction_persistence_frames:
            result.object_interaction = True
            classes = sorted({o.object_class for o in handheld_objects})
            result.reasons.append(f"sustained hand proximity to {'/'.join(classes)} for {state.object_interaction_count} frames")

        return result

    def reset(self, track_id):
        self._tracks.pop(track_id, None)

    @staticmethod
    def _object_near_a_wrist(obj, keypoints_xy, keypoints_confidence, proximity_ratio: float) -> bool:
        from backend.behavior.geometry import L_WRIST, R_WRIST, _valid, _kp_confident  # local import: internal helpers, not part of geometry.py's public surface
        if keypoints_xy is None:
            return False
        diagonal = _bbox_diagonal(obj.bbox)
        if diagonal <= 0:
            return False
        threshold = diagonal * proximity_ratio
        for idx in (L_WRIST, R_WRIST):
            if len(keypoints_xy) <= idx:
                continue
            pt = keypoints_xy[idx]
            if not _valid(pt) or not _kp_confident(keypoints_confidence, idx, 0.35):
                continue
            if _point_to_bbox_distance(pt, obj.bbox) <= threshold:
                return True
        return False

    def evaluate_interactions(
        self,
        tracks_this_frame: Dict[str, dict],  # track_id -> {"bbox": BoundingBox, "yaw_deg": Optional[float]}
        results: Dict[str, SecondaryBehaviors],  # mutated in place — same dict process_track's results were collected into this frame
    ) -> None:
        """PEER_INTERACTION / GROUP_INTERACTION: pairwise proximity +
        mutual orientation, evaluated once per frame across ALL currently-
        visible tracks (not per-track in isolation, since this is
        inherently a between-people signal). Conservative on purpose: both
        people must be within a real distance threshold AND both
        genuinely oriented toward each other (not just one glancing) for a
        frame to count as evidence at all, and that evidence must persist
        — a single frame of proximity (e.g. walking past) is never
        promoted to an interaction."""
        cfg = self.config
        ids = list(tracks_this_frame.keys())
        pair_evidence_this_frame: Dict[str, set] = {tid: set() for tid in ids}

        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                a_id, b_id = ids[i], ids[j]
                a, b = tracks_this_frame[a_id], tracks_this_frame[b_id]
                a_center, b_center = _bbox_center(a["bbox"]), _bbox_center(b["bbox"])
                distance = math.hypot(a_center[0] - b_center[0], a_center[1] - b_center[1])
                if distance > cfg.interaction_max_distance_px:
                    continue
                if a.get("yaw_deg") is None or b.get("yaw_deg") is None:
                    continue  # no orientation evidence for one of them — do not guess mutual orientation
                # Image yaw only supports left/right orientation, not a
                # calibrated bearing in world coordinates.
                dx = b_center[0] - a_center[0]
                width = max(a["bbox"].x2-a["bbox"].x1, b["bbox"].x2-b["bbox"].x1, 1.0)
                if abs(dx) < 0.25 * width or distance > 2.5 * width:
                    continue
                direction = 1 if dx > 0 else -1
                a_oriented = a["yaw_deg"] * direction >= cfg.primary_yaw_threshold_deg
                b_oriented = b["yaw_deg"] * -direction >= cfg.primary_yaw_threshold_deg
                if a_oriented and b_oriented:
                    pair_evidence_this_frame[a_id].add(b_id)
                    pair_evidence_this_frame[b_id].add(a_id)

        for track_id in ids:
            state = self._state(track_id)
            current_partners = pair_evidence_this_frame[track_id]
            for partner_id in list(state.interaction_partners.keys()):
                if partner_id not in current_partners:
                    state.interaction_partners[partner_id] = 0
            for partner_id in current_partners:
                state.interaction_partners[partner_id] = state.interaction_partners.get(partner_id, 0) + 1

            confirmed_partners = [pid for pid, count in state.interaction_partners.items() if count >= cfg.interaction_persistence_frames]
            if not confirmed_partners:
                continue
            result = results.get(track_id)
            if result is None:
                continue
            if len(confirmed_partners) >= 2:
                result.group_interaction = True
                result.reasons.append(f"sustained mutual orientation with {len(confirmed_partners)} nearby tracks: {confirmed_partners}")
            else:
                result.peer_interaction = True
                result.reasons.append(f"sustained mutual orientation with track {confirmed_partners[0]}")


def resolve_canonical_behaviors(
    primary_pose_label,
    secondary: Optional[SecondaryBehaviors | dict] = None,
) -> Tuple[str, List[str]]:
    """
    Centralized behavior-state resolution:
    Resolves the single dominant primary behavior for clean, uncluttered display
    in the annotated video and monitoring table.
    """
    raw_primary = getattr(primary_pose_label, "value", primary_pose_label)
    raw_primary_str = str(raw_primary) if raw_primary is not None else "insufficient_evidence"

    if raw_primary_str in ("Looking_Away", "Looking Away"):
        primary = "Looking Away"
    elif raw_primary_str in ("insufficient_evidence", "Insufficient Evidence"):
        primary = "Insufficient Evidence"
    elif raw_primary_str == "Writing":
        primary = "Writing"
    elif raw_primary_str == "Focused":
        primary = "Focused"
    else:
        primary = raw_primary_str

    if secondary is None:
        return primary, []

    sec_dict = secondary.as_dict() if hasattr(secondary, "as_dict") else (secondary if isinstance(secondary, dict) else {})
    if not sec_dict:
        return primary, []

    # Single dominant behavior selection (priority-based)
    if sec_dict.get("using_mobile_phone"):
        resolved_primary = "Using Mobile Phone"
    elif sec_dict.get("raising_hand"):
        resolved_primary = "Raising Hand"
    elif sec_dict.get("turning_around"):
        resolved_primary = "Turning Around"
    elif sec_dict.get("group_interaction"):
        resolved_primary = "Group Interaction"
    elif sec_dict.get("peer_interaction"):
        resolved_primary = "Possible Peer Interaction"
    elif sec_dict.get("using_laptop"):
        resolved_primary = "Using Laptop"
    elif sec_dict.get("sleeping"):
        resolved_primary = "Sleeping"
    elif sec_dict.get("reading"):
        resolved_primary = "Reading"
    elif sec_dict.get("standing"):
        resolved_primary = "Standing"
    elif sec_dict.get("mobile_phone_detected"):
        resolved_primary = "Mobile Phone"
    elif sec_dict.get("earphones_present"):
        resolved_primary = "Earphones Present"
    elif primary != "Writing" and sec_dict.get("object_interaction") and not (sec_dict.get("using_mobile_phone") or sec_dict.get("using_laptop")):
        resolved_primary = "Handling Object"
    else:
        resolved_primary = primary

    return resolved_primary, []
