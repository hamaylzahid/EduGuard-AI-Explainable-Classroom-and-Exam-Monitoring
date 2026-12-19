"""Live-camera tuning.

Everything here is applied ONLY to live sessions; video analysis never imports or calls it.

Why it exists
-------------
The behaviour rules were validated on recorded video at 25-30 frames per second and count *frames*
("hold for 5 frames"). A live camera on a laptop CPU is analysed at roughly 1-6 frames per second, so the same
frame counts mean many seconds of holding still. The helpers below therefore:

* express the live rule windows in SECONDS and convert them to frames from the measured frame rate,
* confirm phone/object detections over two detector runs instead of trusting a single weak guess,
* measure eye closure (the pose model has no eyelid keypoints) so "eyes closed for about a second" can say Sleeping.
"""
from __future__ import annotations

import math
from collections import deque
from typing import Dict, List, Optional

# Live rule windows, in seconds of real time.
LOOKING_AWAY_S = 0.8
STABLE_LABEL_S = 0.7
RAISE_HAND_S = 0.5
TURNING_S = 1.2
SLEEP_HEAD_DOWN_S = 2.0
EYES_CLOSED_S = 1.0
READING_S = 1.5
STANDING_S = 1.5
OBJECT_USE_S = 1.0

# What each profile means for a live camera. The pose model is the nano one on CPU (see live_fast_pose_on_cpu).
LIVE_PROFILES = {
    "fast_cpu": {"pose_interval": 1, "object_detection_interval": 4, "inference_max_dimension": 512, "od_imgsz": 512},
    "balanced_cpu": {"pose_interval": 1, "object_detection_interval": 2, "inference_max_dimension": 640, "od_imgsz": 640},
    "high_accuracy": {"pose_interval": 1, "object_detection_interval": 1, "inference_max_dimension": 640, "od_imgsz": 768},
}


def _clamp(v: float, lo: int, hi: int) -> int:
    return int(max(lo, min(hi, round(v))))


def pace_to_frame_rate(orchestrator, now: float) -> None:
    """Called before every live frame: measure the real time between frames and convert the seconds-based live rule
    windows into frame counts, and scale the hand-movement threshold (distance per frame) the same way."""
    last = getattr(orchestrator, "_live_last_ts", None)
    orchestrator._live_last_ts = now
    if last is None:
        return
    dt = max(0.02, min(now - last, 3.0))
    ema = getattr(orchestrator, "_live_dt_ema", dt)
    ema = 0.7 * ema + 0.3 * dt
    orchestrator._live_dt_ema = ema

    orchestrator.stale_gap_seconds = max(1.5, 3.0 * ema)   # slow analysis must not look like "student was away"
    pcfg = orchestrator.engine.config
    base = getattr(orchestrator, "_live_base_wrist_thr", None)
    if base:
        pcfg.wrist_movement_threshold = base * min(6.0, max(1.0, ema * 25.0))
    pcfg.yaw_persistence_frames = _clamp(LOOKING_AWAY_S / ema, 2, 6)
    stable = _clamp(STABLE_LABEL_S / ema, 2, min(5, pcfg.label_history_len))
    pcfg.min_behavior_persistence_frames = stable
    orchestrator.engine.stabilizer.default_persistence_frames = stable

    ecfg = orchestrator.extended_engine.config
    od_every = max(1, getattr(orchestrator, "object_detection_interval", 1))
    ecfg.raise_hand_persistence_frames = _clamp(RAISE_HAND_S / ema, 2, 5)
    ecfg.turning_persistence_frames = _clamp(TURNING_S / ema, 3, 8)
    ecfg.sleeping_persistence_frames = _clamp(SLEEP_HEAD_DOWN_S / ema, 4, 20)
    ecfg.reading_persistence_frames = _clamp(READING_S / ema, 3, 6)
    ecfg.standing_persistence_frames = _clamp(STANDING_S / ema, 3, 8)
    # Object rules only advance on frames where the object detector ran.
    uses = _clamp(OBJECT_USE_S / (ema * od_every), 2, 5)
    ecfg.phone_usage_persistence_frames = uses
    ecfg.laptop_usage_persistence_frames = uses
    ecfg.object_interaction_persistence_frames = uses


def _iou(a, b) -> float:
    ix = max(0.0, min(a.x2, b.x2) - max(a.x1, b.x1))
    iy = max(0.0, min(a.y2, b.y2) - max(a.y1, b.y1))
    inter = ix * iy
    if inter <= 0:
        return 0.0
    union = (a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - inter
    return inter / union if union > 0 else 0.0


def hand_regions(people, min_conf: float = 0.30) -> list:
    """Square regions where a phone would be if the person is holding one: just past each visible wrist, in the
    direction the forearm points. The object detector looks at these a second time, enlarged, because a phone in a
    hand is only a few dozen pixels wide in a webcam frame and is easy to miss at full-frame scale."""
    regions = []
    for tp in people or []:
        kp, kc = getattr(tp, "keypoints_xy", None), getattr(tp, "keypoints_confidence", None)
        if kp is None or kc is None or len(kp) < 11 or len(kc) < 11:
            continue
        try:
            if kc[5] >= min_conf and kc[6] >= min_conf:
                shoulder = math.hypot(kp[5][0] - kp[6][0], kp[5][1] - kp[6][1])
            else:
                shoulder = 0.35 * (tp.bbox.x2 - tp.bbox.x1)
            side = max(96.0, min(320.0, 0.9 * shoulder))
            for wrist, elbow in ((9, 7), (10, 8)):
                if kc[wrist] < min_conf:
                    continue
                wx, wy = float(kp[wrist][0]), float(kp[wrist][1])
                if kc[elbow] >= min_conf:
                    ex, ey = float(kp[elbow][0]), float(kp[elbow][1])
                    cx, cy = wx + 0.35 * (wx - ex), wy + 0.35 * (wy - ey)   # the hand lies beyond the wrist
                else:
                    cx, cy = wx, wy
                regions.append((cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2))
        except Exception:  # noqa: BLE001 - a bad keypoint set only means no hand regions for that person
            continue
    return regions


class ConfirmedObjectDetector:
    """Wraps the object detector for live use.

    * Phones are the hardest object, so they are accepted from a lower confidence (0.22); every other class keeps 0.30.
    * A detection is passed on when it is strong, or when the same class was also seen NEAR the same place in the last
      few seconds (not only in the single previous run, and "near" means close, not overlapping: a phone in a moving
      hand barely overlaps itself between two analyses a second apart). One-off weak guesses are dropped.
    * Phones get a second look around each hand (see hand_regions) with the same phone model, enlarged."""

    PHONE_FLOOR = 0.22
    OTHER_FLOOR = 0.30
    PHONE_STRONG = 0.45
    OTHER_STRONG = 0.55
    MEMORY_S = 3.0

    def __init__(self, inner, strong_conf: float = 0.55, min_iou: float = 0.2):
        self._inner = inner
        self._recent: List = []          # (monotonic time, detection) from earlier runs
        self._hands: List = []
        self.last_debug: Dict = {}

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def set_hand_regions(self, regions) -> None:
        self._hands = list(regions or [])

    @staticmethod
    def _near(a, b) -> bool:
        if _iou(a, b) >= 0.05:
            return True
        acx, acy = (a.x1 + a.x2) / 2.0, (a.y1 + a.y2) / 2.0
        bcx, bcy = (b.x1 + b.x2) / 2.0, (b.y1 + b.y2) / 2.0
        size = max(a.x2 - a.x1, a.y2 - a.y1, b.x2 - b.x1, b.y2 - b.y1)
        return math.hypot(acx - bcx, acy - bcy) <= 1.5 * size

    def _hand_pass(self, frame, device, existing) -> List:
        phone_model = getattr(self._inner, "phone_model", None)
        if phone_model is None or frame is None or not self._hands:
            return []
        import cv2
        from backend.inference.object_detection import ObjectDetection
        from backend.inference.schemas import BoundingBox

        H, W = frame.shape[:2]
        found = []
        for (x1, y1, x2, y2) in self._hands[:4]:
            x1, y1, x2, y2 = max(0, int(x1)), max(0, int(y1)), min(W, int(x2)), min(H, int(y2))
            if x2 - x1 < 24 or y2 - y1 < 24:
                continue
            crop = frame[y1:y2, x1:x2]
            scale = max(1.0, 320.0 / max(crop.shape[:2]))
            if scale > 1.0:
                crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
            imgsz = int(min(416, math.ceil(max(crop.shape[:2]) / 32.0) * 32))
            for result in phone_model.predict(source=crop, conf=0.20, classes=[67], imgsz=imgsz, verbose=False, device=device):
                boxes = getattr(result, "boxes", None)
                if boxes is None:
                    continue
                for b, c in zip(boxes.xyxy.detach().cpu().tolist(), boxes.conf.detach().cpu().tolist()):
                    box = BoundingBox(x1=x1 + b[0] / scale, y1=y1 + b[1] / scale, x2=x1 + b[2] / scale, y2=y1 + b[3] / scale)
                    if box.x2 - box.x1 < 8 or box.y2 - box.y1 < 8:
                        continue
                    if any(o.object_class == "mobile_phone" and _iou(o.bbox, box) > 0.3 for o in list(existing) + found):
                        continue
                    found.append(ObjectDetection("mobile_phone", float(c), box))
        return found

    def detect(self, *args, **kwargs):
        import time

        now = time.monotonic()
        raw = list(self._inner.detect(*args, **kwargs))
        frame = args[0] if args else kwargs.get("frame")
        hand_found = []
        try:
            hand_found = self._hand_pass(frame, kwargs.get("device", "cpu"), raw)
        except Exception:  # noqa: BLE001 - the second look is a bonus; the normal detection must never fail because of it
            hand_found = []
        current = [d for d in raw + hand_found
                   if d.confidence >= (self.PHONE_FLOOR if d.object_class == "mobile_phone" else self.OTHER_FLOOR)]
        self._recent = [(t, d) for t, d in self._recent if now - t <= self.MEMORY_S]
        kept = []
        for d in current:
            strong = self.PHONE_STRONG if d.object_class == "mobile_phone" else self.OTHER_STRONG
            if d.confidence >= strong or any(p.object_class == d.object_class and self._near(p.bbox, d.bbox) for _, p in self._recent):
                kept.append(d)
        self._recent.extend((now, d) for d in current)
        self.last_debug = {
            "seen": [f"{d.object_class} {d.confidence:.2f}" for d in sorted(raw + hand_found, key=lambda d: -d.confidence)[:6]],
            "kept": [f"{d.object_class} {d.confidence:.2f}" for d in kept][:6],
            "hand_regions": len(self._hands), "hand_found": len(hand_found),
        }
        return kept


_PRIORITY_LOWERED = False


def lower_process_priority() -> None:
    """Live only. The models and the browser (and the webcam driver) share one computer. If the analysis wins every
    scheduling fight the camera picture stalls and the webcam can fail to start again ("Timeout starting video
    source"). Running the analysis just below normal priority lets the browser and camera always go first; the models
    simply take whatever CPU is left. Best effort: never raises."""
    global _PRIORITY_LOWERED
    if _PRIORITY_LOWERED:
        return
    try:
        import os
        import sys

        if sys.platform == "win32":
            import ctypes

            kernel32 = ctypes.windll.kernel32
            kernel32.SetPriorityClass(kernel32.GetCurrentProcess(), 0x00004000)  # BELOW_NORMAL_PRIORITY_CLASS
        else:
            os.nice(5)
        _PRIORITY_LOWERED = True
    except Exception:  # noqa: BLE001 - priority is an optimisation, not a requirement
        pass


def restore_process_priority() -> None:
    global _PRIORITY_LOWERED
    if not _PRIORITY_LOWERED:
        return
    try:
        import sys

        if sys.platform == "win32":
            import ctypes

            kernel32 = ctypes.windll.kernel32
            kernel32.SetPriorityClass(kernel32.GetCurrentProcess(), 0x00000020)  # NORMAL_PRIORITY_CLASS
        # POSIX: a niceness raise cannot be undone without privileges, so it is simply left as it is.
    except Exception:  # noqa: BLE001
        pass
    _PRIORITY_LOWERED = False


class EyeClosureEstimator:
    """Estimates how long a person's eyes have been closed.

    The pose model has no eyelid points, so this looks at the small image patch around each eye keypoint. An open eye
    (dark iris, white of the eye, lashes) has a wide brightness range; a closed lid is smooth skin with a thin lash
    line. The measure is compared with that same person's own recent 'open' level, so lighting, skin tone and glasses
    do not matter much. Eyes count as closed when the measure falls below `closed_ratio` of their open level; a blink
    is far shorter than `EYES_CLOSED_S`. Only evaluated when the face is large enough and roughly facing the camera;
    otherwise it returns None (no evidence), never a guess."""

    MIN_EYE_DIST_PX = 26.0
    # The face must be clearly frontal. A turned head changes the brightness of the eye patches on its own, which
    # used to read as "eyes closed" (a head turn then showed up as Sleeping), so the gates are tight.
    MAX_NOSE_OFFSET = 0.30   # nose may sit at most this fraction of the eye distance off the eye midpoint
    MAX_EYE_TILT = 0.35      # a rolled/tilted head changes the patches too

    def __init__(self, closed_ratio: float = 0.68, history: int = 90, min_open_samples: int = 4):
        self.closed_ratio = closed_ratio
        self.history = history
        self.min_open_samples = min_open_samples
        self._samples: Dict[str, deque] = {}   # (left eye, right eye) measures while the eyes were open
        self._closed_since: Dict[str, Optional[float]] = {}

    def _measure(self, gray, cx: float, cy: float, d: float) -> Optional[float]:
        import numpy as np

        hw, hh = max(4, int(0.30 * d)), max(3, int(0.17 * d))
        x1, x2 = int(cx) - hw, int(cx) + hw
        y1, y2 = int(cy) - hh, int(cy) + hh
        H, W = gray.shape[:2]
        if x1 < 0 or y1 < 0 or x2 >= W or y2 >= H:
            return None
        patch = gray[y1:y2, x1:x2]
        if patch.size < 40:
            return None
        lo, hi = np.percentile(patch, [6, 94])
        return float(hi - lo)

    def update(self, track_id: str, frame, keypoints_xy, keypoints_conf, ts: float) -> Optional[float]:
        """Returns seconds the eyes have been closed (0.0 when open), or None when it cannot be judged."""
        try:
            import cv2

            if keypoints_xy is None or keypoints_conf is None or len(keypoints_xy) < 3:
                return self._reset(track_id)
            nose, le, re = keypoints_xy[0], keypoints_xy[1], keypoints_xy[2]
            if min(keypoints_conf[0], keypoints_conf[1], keypoints_conf[2]) < 0.5:
                return self._reset(track_id)
            d = math.hypot(le[0] - re[0], le[1] - re[1])
            if d < self.MIN_EYE_DIST_PX:
                return self._reset(track_id)
            # Frontal faces only: the nose must sit right between the eyes and the eye line must be level.
            if abs(nose[0] - (le[0] + re[0]) / 2.0) > self.MAX_NOSE_OFFSET * d:
                return self._reset(track_id)
            if abs(le[1] - re[1]) > self.MAX_EYE_TILT * d:
                return self._reset(track_id)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            m1 = self._measure(gray, le[0], le[1], d)
            m2 = self._measure(gray, re[0], re[1], d)
            if m1 is None or m2 is None:
                return self._reset(track_id)
            samples = self._samples.setdefault(track_id, deque(maxlen=self.history))
            if len(samples) >= self.min_open_samples:
                left = sorted(s[0] for s in samples)
                right = sorted(s[1] for s in samples)
                b1 = left[int(0.85 * (len(left) - 1))]
                b2 = right[int(0.85 * (len(right) - 1))]
            else:
                b1 = b2 = None
            if b1 is None or b1 < 14.0 or b2 < 14.0:
                samples.append((m1, m2))   # still learning what 'open' looks like for this person
                return self._reset(track_id)
            # BOTH eyes must be below their own open level (one closed eye is not evidence of sleeping).
            if m1 < self.closed_ratio * b1 and m2 < self.closed_ratio * b2:
                since = self._closed_since.get(track_id)
                if since is None:
                    since = ts
                    self._closed_since[track_id] = since
                # Never exactly 0.0: 0.0 means "measured open", anything above means "closed right now".
                return max(0.001, ts - since)     # closed samples are not added to the open baseline
            samples.append((m1, m2))
            self._closed_since[track_id] = None
            return 0.0
        except Exception:  # noqa: BLE001 - this is an extra signal; it must never break live analysis
            return self._reset(track_id)

    def _reset(self, track_id: str) -> None:
        self._closed_since[track_id] = None
        return None


def configure_live_orchestrator(orchestrator, object_detector, profile: str) -> None:
    """One place that switches the live-only behaviour on."""
    orchestrator.engine.config.head_yaw_assist = True
    orchestrator._live_base_wrist_thr = orchestrator.engine.config.wrist_movement_threshold
    orchestrator.extended_engine.live_assist = True
    orchestrator.extended_engine.live_eyes_closed_seconds = EYES_CLOSED_S
    orchestrator.live_eye_estimator = EyeClosureEstimator()
    # A slow analysis rate must not drop objects or hold back new students: keep the last objects for 3 s and trust a new
    # student after 2 analysed frames (the defaults are tuned for 25-30 frames per second of recorded video).
    orchestrator.od_hold_seconds = 3.0
    orchestrator.identity_min_frames = 2
    orchestrator.identity_min_seconds = 0.8
    # Per-frame labels: every analysed frame gets its own label (no frame-count windows). See services/live_instant.py.
    from backend.services.live_instant import LiveInstantClassifier

    ext = orchestrator.extended_engine.config
    orchestrator.live_instant = LiveInstantClassifier(
        yaw_look_deg=orchestrator.engine.config.yaw_threshold_deg,
        turn_multiplier=ext.turning_yaw_multiplier,
        standing_knee_angle_min=ext.standing_knee_angle_min,
        standing_vertical_ratio_min=ext.standing_vertical_ratio_min,
    )
