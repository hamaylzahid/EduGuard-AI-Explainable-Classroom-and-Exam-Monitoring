"""Live-camera per-frame behaviour labels.

Applied ONLY to live sessions (switched on by services/live_tuning.configure_live_orchestrator). Video analysis never
imports this module.

Why it exists
-------------
The shared behaviour engines confirm a behaviour only after it has been seen for N consecutive *frames*. A live camera on a
laptop CPU is analysed at about 2-6 frames per second, so those windows turned into 1-5 seconds of waiting: a raised hand
showed up about two seconds late, a quick head turn never confirmed (so the label stayed "Focused"), and the slow
head-down / eye-closure rules fired on the wrong evidence (a turned head read as "Sleeping").

This classifier decides the label of every student on every analysed frame, straight from that frame's pose:

* No frame counting. Pose geometry (head turn, raised wrist, standing legs) is judged on the current frame only.
  A small hysteresis band (a higher value to switch ON, a lower one to switch OFF) stops the label chattering when a
  measurement sits right on a threshold. It adds no delay.
* Sleeping is the one state that is a *condition over time*, not a movement, so it is timed in real seconds
  (eyes closed with a frontal face, or the head deeply down and still). It can never fire while the head is turned or a
  hand is up. This is what stops "I turned my head and it says Sleeping".
* Phone detections that look like a raised hand are rejected (a raised hand is not phone use).

Alerts, risk scores and events are NOT changed: they still use the temporally confirmed evidence.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Tuple

from backend.behavior.extended_rules import ExtendedBehaviorEngine
from backend.behavior.geometry import (
    L_ELBOW, L_EYE, L_SHOULDER, L_WRIST, NOSE, R_ELBOW, R_EYE, R_SHOULDER, R_WRIST,
    _kp_confident, _valid, compute_standing,
)

# ---- Hysteresis (degrees of head turn) -----------------------------------------------------------------------------
LOOK_EXIT_FRACTION = 0.75        # leave "Looking Away" at 75% of the enter angle
TURN_EXIT_FRACTION = 0.80        # leave "Turning Around" at 80% of the enter angle

# ---- Raised hand ---------------------------------------------------------------------------------------------------
RAISE_MIN_CONF = 0.35            # wrist/shoulder/elbow keypoint confidence needed to judge the hand
RAISE_EXIT_MARGIN = 0.05         # wrist must drop this fraction of the person's height below the reference to switch off

# ---- Sleeping (timed in real seconds, never frames) ----------------------------------------------------------------
SLEEP_EYES_S = 1.0               # both eyes measured closed on a frontal face
SLEEP_HEAD_DOWN_S = 2.0          # head deeply down and still (rules: 3-5 s minimum)
DEEP_DROP = 0.40                 # nose this far (x shoulder width) below the person's usual upright level...
DEEP_ABS = 0.45                  # ...and the nose is this close to the shoulder line
DEEP_ABS_ALWAYS = 0.12           # nose practically at the shoulder line counts as deep on its own
MILD_DROP = 0.15                 # head clearly lowered (desk / book work)
REF_WINDOW_S = 30.0              # how long the "usual upright level" memory is
REF_MIN_SAMPLES = 4
ROLL_SLEEP_DEG = 38.0            # head tilted sideways like this (resting on a shoulder or hand)...
ROLL_SLEEP_S = 4.0               # ...and held for this long, still, counts as sleeping

# ---- Phone guards ---------------------------------------------------------------------------------------------------
PHONE_MIN_CONF = 0.30            # same floor as the live detector; weak guesses are already filtered by its 2-run check
PHONE_RAISED_MIN_CONF = 0.60     # a SQUARISH box on a raised hand must be this sure (a hand misread as a phone)
PHONE_ELONGATED_RATIO = 1.6      # long side / short side: a phone box is tall or wide, a hand box is squarish
PHONE_MAX_AREA_FRAC = 0.50       # a "phone" bigger than this share of the student box is a hand/face
PHONE_USE_RATIO = 1.0            # wrist-to-phone distance (x phone diagonal) that counts as holding it
LAPTOP_USE_RATIO = 1.6

GAP_RESET_S = 1.5                # a student unseen for this long starts fresh
MISSING_HOLD_S = 0.6             # keep the last label this long when the keypoints drop out for a moment

# Dominant label order (first active one is shown, the rest are returned as extra behaviours).
_ORDER: List[Tuple[str, str]] = [
    ("using_mobile_phone", "Using Mobile Phone"),
    ("sleeping", "Sleeping"),
    ("standing", "Standing"),
    ("raising_hand", "Raising Hand"),
    ("turning_around", "Turning Around"),
    ("looking_away", "Looking Away"),
    ("group_interaction", "Group Interaction"),
    ("peer_interaction", "Possible Peer Interaction"),
    ("using_laptop", "Using Laptop"),
    ("reading", "Reading"),
    ("mobile_phone", "Mobile Phone"),
    ("earphones_present", "Earphones Present"),
    ("writing", "Writing"),
    ("object_interaction", "Handling Object"),
]


def _hyst(prev: bool, value: Optional[float], enter: float, leave: float) -> bool:
    if value is None:
        return False
    return value >= (leave if prev else enter)


@dataclass
class LivePose:
    """Everything judged from ONE frame of one student (plus the small hysteresis / timer state)."""
    kp: Optional[list]
    kc: Optional[list]
    yaw_abs: Optional[float] = None
    looking_away: bool = False
    turning_around: bool = False
    raised_left: bool = False
    raised_right: bool = False
    standing: bool = False
    head_height: Optional[float] = None
    head_drop: Optional[float] = None
    head_roll: Optional[float] = None
    roll_sleep: bool = False
    head_mild_down: bool = False
    head_deep_down: bool = False
    eyes_sleep: bool = False
    head_sleep: bool = False
    writing: bool = False
    no_evidence: bool = False

    @property
    def raising_hand(self) -> bool:
        return self.raised_left or self.raised_right


@dataclass
class InstantResult:
    label: str
    behaviors: List[str]
    flags: Dict[str, bool] = field(default_factory=dict)


@dataclass
class _TrackState:
    looking: bool = False
    turning: bool = False
    raised_left: bool = False
    raised_right: bool = False
    heads: Deque[Tuple[float, float]] = field(default_factory=deque)
    deep_since: Optional[float] = None
    roll_since: Optional[float] = None
    last_ts: Optional[float] = None
    last_good: Optional[InstantResult] = None
    last_good_ts: float = 0.0


class LiveInstantClassifier:
    def __init__(
        self,
        yaw_look_deg: float = 15.0,
        turn_multiplier: float = 1.6,
        standing_knee_angle_min: float = 160.0,
        standing_vertical_ratio_min: float = 0.75,
    ):
        self.look_enter = float(yaw_look_deg)
        self.look_exit = self.look_enter * LOOK_EXIT_FRACTION
        self.turn_enter = self.look_enter * float(turn_multiplier)
        self.turn_exit = self.turn_enter * TURN_EXIT_FRACTION
        self.knee_min = standing_knee_angle_min
        self.vertical_min = standing_vertical_ratio_min
        self._tracks: Dict[str, _TrackState] = {}

    def reset(self, track_id: Optional[str] = None) -> None:
        if track_id is None:
            self._tracks.clear()
        else:
            self._tracks.pop(track_id, None)

    # ------------------------------------------------------------------------------------------------------------------
    # 1. Judge the pose of this frame
    # ------------------------------------------------------------------------------------------------------------------
    def observe(self, track_id: str, evidence, kp, kc, bbox, ts: float) -> LivePose:
        st = self._tracks.get(track_id)
        if st is None or (st.last_ts is not None and ts - st.last_ts > GAP_RESET_S):
            st = self._tracks[track_id] = _TrackState()
        st.last_ts = ts
        pose = LivePose(kp=kp, kc=kc)

        # Head turn: this frame's yaw only, with a small hysteresis band.
        yaw = getattr(evidence, "raw_yaw_deg", None)
        if yaw is not None and math.isfinite(yaw):
            a = abs(yaw)
            pose.yaw_abs = a
            st.turning = _hyst(st.turning, a, self.turn_enter, self.turn_exit)
            st.looking = st.turning or _hyst(st.looking, a, self.look_enter, self.look_exit)
        else:
            st.turning = st.looking = False
        pose.turning_around = st.turning
        pose.looking_away = st.looking and not st.turning

        # Raised hand: this frame's wrist against the shoulder (or the chin when the shoulders are out of frame).
        person_h = max(1.0, float(bbox.y2) - float(bbox.y1)) if bbox is not None else 1.0
        margin = RAISE_EXIT_MARGIN * person_h
        chin_y = self._chin_y(kp, kc)
        st.raised_left = self._raised(st.raised_left, kp, kc, L_WRIST, L_SHOULDER, R_SHOULDER, L_ELBOW, chin_y, margin)
        st.raised_right = self._raised(st.raised_right, kp, kc, R_WRIST, R_SHOULDER, L_SHOULDER, R_ELBOW, chin_y, margin)
        pose.raised_left, pose.raised_right = st.raised_left, st.raised_right

        # Standing legs (needs hips, knees and ankles in view; otherwise simply "not standing").
        try:
            pose.standing = compute_standing(kp, kc, knee_angle_min=self.knee_min, vertical_ratio_min=self.vertical_min) is True
        except Exception:  # noqa: BLE001 - one bad keypoint set must not break the frame
            pose.standing = False

        # Head height against this student's own usual upright level (robust, time-based memory).
        hh = getattr(evidence, "head_height", None)
        while st.heads and ts - st.heads[0][0] > REF_WINDOW_S:
            st.heads.popleft()
        if hh is not None and math.isfinite(hh):
            pose.head_height = hh
            ref = self._reference(st)
            drop = (ref - hh) if ref is not None else None
            pose.head_drop = drop
            deep = hh <= DEEP_ABS_ALWAYS or (drop is not None and drop >= DEEP_DROP and hh <= DEEP_ABS)
            pose.head_deep_down = deep
            pose.head_mild_down = deep or (drop is not None and drop >= MILD_DROP)
            if not deep:   # the "upright level" must not learn from a head that is on the desk
                st.heads.append((ts, hh))

        pose.writing = getattr(evidence, "writing_evidence", None) is True
        pose.no_evidence = (yaw is None or not math.isfinite(yaw)) and pose.head_height is None

        # Sleeping: timed in seconds, and impossible while the head is turned or a hand is up.
        busy = pose.raising_hand or st.looking or st.turning
        eyes_s = getattr(evidence, "eyes_closed_seconds", None)
        pose.eyes_sleep = eyes_s is not None and eyes_s >= SLEEP_EYES_S and not busy
        eyes_open_now = eyes_s is not None and eyes_s <= 0.0
        if pose.head_deep_down and not pose.writing and not busy and not eyes_open_now:
            if st.deep_since is None:
                st.deep_since = ts
        else:
            st.deep_since = None
        pose.head_sleep = st.deep_since is not None and ts - st.deep_since >= SLEEP_HEAD_DOWN_S

        # Head tilted sideways for a while (resting on a shoulder or hand): the eye line is no longer level.
        roll = None
        if self._ok(kp, kc, 1, 0.5) and self._ok(kp, kc, 2, 0.5):
            dx, dy = kp[2][0] - kp[1][0], kp[2][1] - kp[1][1]
            if abs(dx) + abs(dy) > 1e-6:
                a = abs(math.degrees(math.atan2(dy, dx)))
                roll = min(a, 180.0 - a)
        pose.head_roll = roll
        if roll is not None and roll >= ROLL_SLEEP_DEG and not pose.writing and not busy and not eyes_open_now:
            if st.roll_since is None:
                st.roll_since = ts
        else:
            st.roll_since = None
        pose.roll_sleep = st.roll_since is not None and ts - st.roll_since >= ROLL_SLEEP_S
        return pose

    # ------------------------------------------------------------------------------------------------------------------
    # 2. Remove phone detections that are really a raised hand
    # ------------------------------------------------------------------------------------------------------------------
    def filter_objects(self, objects: list, pose: LivePose, kp, kc, bbox) -> list:
        if not objects:
            return objects
        person_area = max(1.0, (float(bbox.x2) - float(bbox.x1)) * (float(bbox.y2) - float(bbox.y1))) if bbox is not None else 1.0
        kept = []
        for o in objects:
            if o.object_class != "mobile_phone":
                kept.append(o)
                continue
            ob = o.bbox
            area = max(0.0, ob.x2 - ob.x1) * max(0.0, ob.y2 - ob.y1)
            if o.confidence < PHONE_MIN_CONF or area > PHONE_MAX_AREA_FRAC * person_area:
                continue
            w, h = max(1.0, ob.x2 - ob.x1), max(1.0, ob.y2 - ob.y1)
            elongated = max(w, h) / min(w, h) >= PHONE_ELONGATED_RATIO
            if o.confidence < PHONE_RAISED_MIN_CONF and not elongated and self._near_raised_wrist(o, pose):
                continue   # a squarish, unsure box on a raised hand: a hand misread as a phone
            kept.append(o)
        return kept

    # ------------------------------------------------------------------------------------------------------------------
    # 3. Final per-frame label
    # ------------------------------------------------------------------------------------------------------------------
    def classify(self, track_id: str, pose: LivePose, objects: list, secondary, evidence, ts: float) -> InstantResult:
        st = self._tracks.setdefault(track_id, _TrackState())
        phones = [o for o in objects if o.object_class == "mobile_phone"]
        laptops = [o for o in objects if o.object_class == "laptop"]
        classes = {o.object_class for o in objects}
        has_material = bool(classes & {"book", "lecture_notes"})

        near = ExtendedBehaviorEngine._object_near_a_wrist
        phone_use = any(near(o, pose.kp, pose.kc, PHONE_USE_RATIO) for o in phones)
        laptop_use = any(near(o, pose.kp, pose.kc, LAPTOP_USE_RATIO) for o in laptops)

        sleeping = (pose.eyes_sleep and not phone_use) or (
            (pose.head_sleep or pose.roll_sleep) and not (has_material or phones or laptops))
        flags = {
            "using_mobile_phone": phone_use,
            "sleeping": sleeping,
            "standing": pose.standing,
            "raising_hand": pose.raising_hand,
            "turning_around": pose.turning_around,
            "looking_away": pose.looking_away,
            "group_interaction": bool(getattr(secondary, "group_interaction", False)),
            "peer_interaction": bool(getattr(secondary, "peer_interaction", False)),
            "using_laptop": laptop_use,
            "reading": pose.head_mild_down and has_material and not pose.writing,
            "mobile_phone": bool(phones) and not phone_use,
            "earphones_present": "earphones" in classes,
            "writing": pose.writing,
            "object_interaction": bool(getattr(secondary, "object_interaction", False)) and not (phone_use or laptop_use),
        }
        active = [name for key, name in _ORDER if flags[key]]

        if active:
            result = InstantResult(label=active[0], behaviors=active, flags=flags)
        elif pose.no_evidence:
            held = st.last_good
            if held is not None and ts - st.last_good_ts <= MISSING_HOLD_S:
                return held   # a one-frame keypoint dropout must not blank the label
            return InstantResult(label="Insufficient Evidence", behaviors=["Insufficient Evidence"], flags=flags)
        else:
            result = InstantResult(label="Focused", behaviors=["Focused"], flags=flags)
        st.last_good, st.last_good_ts = result, ts
        return result

    @staticmethod
    def apply_to_secondary(secondary, result: InstantResult) -> None:
        """Keep the flags shown in the table in step with the label. Phone usage and turning-around are left
        alone on purpose: the risk score and alerts still use their confirmed (temporal) versions."""
        f = result.flags
        secondary.raising_hand = bool(f.get("raising_hand"))
        secondary.standing = bool(f.get("standing"))
        secondary.sleeping = bool(f.get("sleeping"))
        secondary.reading = bool(f.get("reading"))

    # ------------------------------------------------------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _ok(kp, kc, i: int, thr: float) -> bool:
        return kp is not None and len(kp) > i and _valid(kp[i]) and _kp_confident(kc, i, thr)

    def _chin_y(self, kp, kc) -> Optional[float]:
        if not all(self._ok(kp, kc, i, RAISE_MIN_CONF) for i in (NOSE, L_EYE, R_EYE)):
            return None
        le, re = kp[L_EYE], kp[R_EYE]
        eye_dist = math.hypot(le[0] - re[0], le[1] - re[1])
        return kp[NOSE][1] + 1.6 * eye_dist if eye_dist > 1e-6 else None

    def _raised(self, prev: bool, kp, kc, wrist: int, shoulder: int, other: int, elbow: int,
                chin_y: Optional[float], margin: float) -> bool:
        if not self._ok(kp, kc, wrist, RAISE_MIN_CONF):
            return False
        ref = None
        for idx in (shoulder, other):
            if self._ok(kp, kc, idx, RAISE_MIN_CONF):
                ref = kp[idx][1]
                break
        if ref is None:
            ref = chin_y
        if ref is None:
            return False
        wy = kp[wrist][1]
        # A forearm hanging below its own elbow is not a raised hand, whatever the shoulder says.
        if not prev and self._ok(kp, kc, elbow, RAISE_MIN_CONF) and wy >= kp[elbow][1]:
            return False
        return wy < ref + (margin if prev else 0.0)

    def _reference(self, st: _TrackState) -> Optional[float]:
        if len(st.heads) < REF_MIN_SAMPLES:
            return None
        values = sorted(h for _, h in st.heads)
        return values[int(0.85 * (len(values) - 1))]

    @staticmethod
    def _near_raised_wrist(obj, pose: LivePose) -> bool:
        bb = obj.bbox
        diag = math.hypot(bb.x2 - bb.x1, bb.y2 - bb.y1)
        if diag <= 0 or pose.kp is None:
            return False
        for raised, idx in ((pose.raised_left, L_WRIST), (pose.raised_right, R_WRIST)):
            if not raised or len(pose.kp) <= idx or not _valid(pose.kp[idx]):
                continue
            px, py = pose.kp[idx]
            dx = max(bb.x1 - px, 0.0, px - bb.x2)
            dy = max(bb.y1 - py, 0.0, py - bb.y2)
            if math.hypot(dx, dy) <= 0.6 * diag:
                return True
        return False
