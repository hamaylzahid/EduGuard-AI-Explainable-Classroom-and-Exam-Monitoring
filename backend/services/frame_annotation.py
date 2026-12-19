"""
Shared annotation drawing for EduGuard AI.

IMPORTANT:
This module is PRESENTATION ONLY.

It does NOT:
    - run inference
    - modify model predictions
    - modify tracking
    - modify risk scoring
    - modify events
    - modify database state

It only makes the already-computed AI output visually stable.

Display behavior:
    - Bounding box is visually smoothed.
    - Behavior label uses short temporal persistence.
    - A new label must persist long enough before being displayed.
    - Temporary insufficient_evidence does not cause flicker.
    - Label transition is smooth/continuous.
    - Label/card color ALWAYS matches the bounding-box behavior color.
    - Risk border is NOT smoothed.

The actual evidence returned by the orchestrator remains untouched.

USED BY (single shared implementation — no divergent copies):
    - backend/api/pose_primary_video_routes.py (uploaded-video output file + WS preview)
    - backend/api/live_routes.py (live-camera WS preview)
    - scripts/run_video.py (CLI reference tool)
See IMPLEMENTATION_STATUS.md session 14 for why this consolidation mattered —
scripts/run_video.py previously had its own separate, divergent
`_annotate_frame`, which is exactly the "second/inconsistent annotation
system" this module's docstring already warned against.
"""

from __future__ import annotations

import base64
from collections import defaultdict, deque
from typing import Dict, List, Optional

from backend.behavior.schema import PoseBehaviorLabel
from backend.inference.schemas import SessionMode


# ---------------------------------------------------------------------------
# BEHAVIOR COLORS
# ---------------------------------------------------------------------------

# OpenCV BGR format.
#
# These colors are shared by:
#   1. person bounding-box corners
#   2. label card accent
#   3. label text
#
# Therefore the behavior is visually identifiable from one consistent color.
BEHAVIOR_COLORS_BGR = {
    # Core base behaviors
    "Writing": (50, 205, 50),                   # Vibrant Emerald Green
    "Focused": (235, 175, 40),                   # Bright Sky Blue
    "Looking Away": (0, 140, 255),               # Amber Orange
    "insufficient_evidence": (160, 160, 160),    # Slate Gray
    "Insufficient Evidence": (160, 160, 160),    # Slate Gray

    # Extended behaviors
    "Raising Hand": (0, 215, 255),               # Bright Gold / Yellow
    "Turning Around": (210, 50, 210),            # Magenta / Violet
    "Reading": (220, 200, 0),                    # Deep Cyan
    "Standing": (50, 255, 150),                  # Mint / Lime
    "Sleeping": (160, 60, 130),                  # Plum / Purple
    "Possible Peer Interaction": (50, 120, 255), # Coral Orange
    "Peer Interaction": (50, 120, 255),          # Coral Orange
    "Group Interaction": (30, 80, 255),          # Red-Orange
    "Using Mobile Phone": (30, 30, 235),         # Vibrant Crimson Red
    "Mobile Phone": (30, 30, 235),               # Vibrant Crimson Red
    "Using Laptop": (255, 110, 150),             # Electric Indigo
    "Laptop": (255, 110, 150),                   # Electric Indigo
    "Earphones Present": (220, 220, 80),
    "Using Earphones": (220, 220, 80),           # Teal / Aquamarine
    "Earphones": (220, 220, 80),                 # Teal / Aquamarine
    "Handling Object": (180, 105, 255),          # Orchid Pink
}


def get_behavior_color(label: str) -> tuple[int, int, int]:
    """
    Returns the BGR color for a behavior label or composite label.
    Never silently falls back to Focused.
    """
    if not label:
        return (200, 200, 200)

    # Exact match first
    if label in BEHAVIOR_COLORS_BGR:
        return BEHAVIOR_COLORS_BGR[label]

    # If composite (e.g. "Writing | Raising Hand"), prioritize high-salience / secondary colors
    parts = [p.strip() for p in label.split("|")]
    priority_order = [
        "Using Mobile Phone", "Mobile Phone",
        "Looking Away", "Turning Around", "Sleeping",
        "Raising Hand",
        "Group Interaction", "Possible Peer Interaction", "Peer Interaction",
        "Standing", "Reading", "Using Laptop", "Laptop",
        "Using Earphones", "Earphones",
        "Writing", "Focused", "Insufficient Evidence", "insufficient_evidence",
    ]
    for prio in priority_order:
        for part in parts:
            if part.lower() == prio.lower():
                return BEHAVIOR_COLORS_BGR.get(prio, (200, 200, 200))

    for part in parts:
        if part in BEHAVIOR_COLORS_BGR:
            return BEHAVIOR_COLORS_BGR[part]

    return (200, 200, 200)


from backend.behavior.extended_rules import resolve_canonical_behaviors


def format_canonical_behavior(primary_label, secondary=None) -> str:
    """
    Format a single, authoritative canonical display label representing the
    dominant active behavior for the video annotation, monitoring table, and snapshots.
    """
    # If primary_label already contains a pipeline separator " | ", extract the base label
    if isinstance(primary_label, str) and " | " in primary_label:
        base_primary = primary_label.split(" | ")[0].strip()
    else:
        base_primary = primary_label

    resolved_primary, _ = resolve_canonical_behaviors(base_primary, secondary)
    return resolved_primary


# ---------------------------------------------------------------------------
# RISK COLORS
# ---------------------------------------------------------------------------

RISK_BORDER_COLOR_BGR = {
    "LOW": None,               # Normal risk: no cluttering outer box
    "MEDIUM": (0, 215, 255),   # Amber alert
    "HIGH": (0, 0, 255),       # Bright Red alert
    "CRITICAL": (0, 0, 255),   # Bright Red alert
}


# ---------------------------------------------------------------------------
# DISPLAY-ONLY TEMPORAL SMOOTHER
# ---------------------------------------------------------------------------

class DisplayLabelSmoother:
    """
    Presentation-only temporal renderer.

    This class NEVER changes the actual AI result.

    It only decides which already-computed label should currently be DRAWN.

    The important behavior is:

        Real AI label changes
                |
                v
        short temporal persistence
                |
                v
        displayed label changes

    This prevents rapid frame-by-frame label flickering while avoiding the
    previous overly-long 1.25 second delay.

    IMPORTANT:
    The smoothing is based on VIDEO TIME, not wall-clock processing time.
    Therefore slow model inference does not make the visual behavior lag
    relative to the source video.
    """

    def __init__(
        self,
        # Reduced from 1.25s.
        #
        # 0.60s gives enough persistence to prevent rapid flicker while
        # allowing genuine behavior changes to appear much earlier.
        min_hold_seconds: float = 0.25,

        # Keep the visual history short so genuine behavior changes
        # are reflected quickly without frame-to-frame flicker.
        history_seconds: float = 0.75,

        # Bounding-box EMA.
        bbox_alpha: float = 0.35,

        mode: SessionMode = SessionMode.CLASSROOM_MODE,
    ):
        self.min_hold_seconds = float(min_hold_seconds)
        self.mode = mode
        self.history_seconds = float(history_seconds)
        self.bbox_alpha = float(bbox_alpha)

        self._displayed = {}
        self._candidate = {}
        self._candidate_since = {}
        self._history = defaultdict(deque)

        # Display-only bbox state.
        self._bbox = {}

        # Display-only label position state.
        self._label_pos = {}

    @staticmethod
    def _normalize(label):
        """
        Normalize behavior labels for DISPLAY ONLY.
        """
        value = getattr(label, "value", label)
        value = str(value)

        if value == "Looking_Away":
            return "Looking Away"
        if value == "insufficient_evidence":
            return "Insufficient Evidence"

        return value

    def _prune_history(self, track_id, video_ts):
        history = self._history[track_id]
        cutoff = video_ts - self.history_seconds

        while history and history[0][0] < cutoff:
            history.popleft()

    def _dominant_label(self, track_id):
        history = self._history[track_id]

        if not history:
            return None

        counts = {}
        latest_index = {}

        for i, (_, label) in enumerate(history):
            counts[label] = counts.get(label, 0) + 1
            latest_index[label] = i

        # Highest count wins.
        #
        # If two labels have the same count, the most recently observed
        # label wins. This helps genuine transitions happen sooner.
        return max(
            counts,
            key=lambda label: (
                counts[label],
                latest_index[label],
            ),
        )

    def get_display_label(self, track_id, real_label, video_ts):
        """
        Display-only temporal persistence.

        NORMAL / CLASSROOM:
            A new behavior must persist for min_hold_seconds.

        EXAM MODE:
            Confirmed Turning Around is immediate. Phones are immediate in both modes.

        This NEVER modifies the underlying AI evidence.
        """

        track_id = str(track_id)
        real_label = self._normalize(real_label)
        video_ts = float(video_ts)

        # ---------------------------------------------------------------
        # First observation
        # ---------------------------------------------------------------
        if track_id not in self._displayed:
            self._displayed[track_id] = real_label
            self._candidate.pop(track_id, None)
            self._candidate_since.pop(track_id, None)
            return real_label

        displayed = self._displayed[track_id]

        # ---------------------------------------------------------------
        # EXAM MODE:
        # Confirmed policy-triggering labels are immediate.
        #
        # Do this BEFORE normal persistence logic.
        # ---------------------------------------------------------------
        if (
            real_label in ("Using Mobile Phone", "Mobile Phone")
            or (self.mode == SessionMode.EXAM_MODE and real_label == "Turning Around")
        ):
            self._displayed[track_id] = real_label
            self._candidate.pop(track_id, None)
            self._candidate_since.pop(track_id, None)
            return real_label

        # ---------------------------------------------------------------
        # Current displayed label continues.
        # Cancel any pending transition.
        # ---------------------------------------------------------------
        if real_label == displayed:
            self._candidate.pop(track_id, None)
            self._candidate_since.pop(track_id, None)
            return displayed

        # ---------------------------------------------------------------
        # Temporary insufficient evidence must not destroy a stable
        # displayed behavior.
        # ---------------------------------------------------------------
        if real_label == "Insufficient Evidence":
            return displayed

        # ---------------------------------------------------------------
        # New behavior candidate.
        #
        # The candidate must remain continuously present.
        # ---------------------------------------------------------------
        if self._candidate.get(track_id) != real_label:
            self._candidate[track_id] = real_label
            self._candidate_since[track_id] = video_ts
            return displayed

        # ---------------------------------------------------------------
        # Candidate is still present.
        # ---------------------------------------------------------------
        candidate_since = self._candidate_since.get(
            track_id,
            video_ts,
        )

        candidate_age = video_ts - candidate_since

        # ---------------------------------------------------------------
        # Normal short temporal persistence.
        # ---------------------------------------------------------------
        if candidate_age >= self.min_hold_seconds:
            self._displayed[track_id] = real_label
            self._candidate.pop(track_id, None)
            self._candidate_since.pop(track_id, None)

        return self._displayed[track_id]

    # -------------------------------------------------------------------
    # DISPLAY-ONLY BBOX SMOOTHING
    # -------------------------------------------------------------------

    def get_display_bbox(self, track_id, bbox):
        """
        Smooth ONLY the rectangle used for rendering.

        The original bbox remains untouched and is still used by the actual
        inference/tracking/risk/evidence pipeline.
        """

        track_id = str(track_id)

        current = (
            float(bbox.x1),
            float(bbox.y1),
            float(bbox.x2),
            float(bbox.y2),
        )

        previous = self._bbox.get(track_id)

        if previous is None:
            self._bbox[track_id] = current
            return current

        a = self.bbox_alpha

        smoothed = tuple(
            a * c + (1.0 - a) * p
            for c, p in zip(current, previous)
        )

        self._bbox[track_id] = smoothed

        return smoothed

    # -------------------------------------------------------------------
    # DISPLAY-ONLY LABEL POSITION SMOOTHING
    # -------------------------------------------------------------------

    def get_display_label_position(
        self,
        track_id,
        x,
        y,
        alpha=0.75,
    ):
        """
        Smooth the visual label anchor with high responsiveness so it stays locked to the head.
        """

        track_id = str(track_id)

        current = (
            float(x),
            float(y),
        )

        previous = self._label_pos.get(track_id)

        if previous is None:
            self._label_pos[track_id] = current
            return current

        a = float(alpha)

        smoothed = (
            a * current[0] + (1.0 - a) * previous[0],
            a * current[1] + (1.0 - a) * previous[1],
        )

        self._label_pos[track_id] = smoothed

        return smoothed

    # -------------------------------------------------------------------
    # RESET
    # -------------------------------------------------------------------

    def reset(self, track_id=None):

        if track_id is None:
            self._displayed.clear()
            self._candidate.clear()
            self._candidate_since.clear()
            self._history.clear()
            self._bbox.clear()
            self._label_pos.clear()
            return

        track_id = str(track_id)

        self._displayed.pop(track_id, None)
        self._candidate.pop(track_id, None)
        self._candidate_since.pop(track_id, None)
        self._history.pop(track_id, None)
        self._bbox.pop(track_id, None)
        self._label_pos.pop(track_id, None)


# ---------------------------------------------------------------------------
# FRAME ANNOTATION
# ---------------------------------------------------------------------------

def annotate_frame(
    cv2_module,
    frame,
    evidences: List,
    last_frame_bboxes: Dict,
    last_frame_risk: Dict,
    secondary_behaviors: Optional[Dict] = None,
    smoother: Optional[DisplayLabelSmoother] = None,
    video_ts: Optional[float] = None,
):
    """
    Draw already-computed AI state onto a frame.

    ZERO inference happens here.

    ZERO decision making happens here.

    The only visual transformations are:

        - bbox smoothing
        - label temporal persistence
        - label-position smoothing
        - visual styling

    The real evidence/risk values remain unchanged.
    """

    # Backward compatibility: if 6th positional arg is DisplayLabelSmoother
    if isinstance(secondary_behaviors, DisplayLabelSmoother):
        smoother = secondary_behaviors
        secondary_behaviors = None

    annotated = frame.copy()

    for evidence in evidences:

        track_id = str(evidence.track_id)

        # ---------------------------------------------------------------
        # Get ORIGINAL bbox from orchestrator.
        # ---------------------------------------------------------------

        bbox = last_frame_bboxes.get(track_id)

        if bbox is None:
            continue

        # ---------------------------------------------------------------
        # Display-only bbox smoothing.
        # ---------------------------------------------------------------

        if (
            smoother is not None
            and video_ts is not None
        ):
            display_bbox = smoother.get_display_bbox(
                track_id,
                bbox,
            )

            x1, y1, x2, y2 = display_bbox

        else:
            x1, y1, x2, y2 = (
                float(bbox.x1),
                float(bbox.y1),
                float(bbox.x2),
                float(bbox.y2),
            )

        p1 = (
            int(round(x1)),
            int(round(y1)),
        )

        p2 = (
            int(round(x2)),
            int(round(y2)),
        )

        # ---------------------------------------------------------------
        # REAL pose behavior label & secondary behaviors.
        # ---------------------------------------------------------------

        raw_pose_label = (
            evidence.stable_label.value
            if isinstance(
                evidence.stable_label,
                PoseBehaviorLabel,
            )
            else str(evidence.stable_label)
        )

        sec = None
        if secondary_behaviors is not None:
            sec = secondary_behaviors.get(track_id) or secondary_behaviors.get(evidence.track_id)

        canonical_label = format_canonical_behavior(raw_pose_label, sec)

        # ---------------------------------------------------------------
        # DISPLAY-ONLY temporal persistence.
        # ---------------------------------------------------------------

        if (
            smoother is not None
            and video_ts is not None
        ):
            display_label = smoother.get_display_label(
                track_id,
                canonical_label,
                video_ts,
            )
        else:
            display_label = canonical_label

        # ---------------------------------------------------------------
        # ONE SOURCE OF COLOR TRUTH.
        #
        # The exact same color is now used for:
        #
        #   bbox
        #   label accent
        #   label text
        #
        # This makes the visual association immediate.
        # ---------------------------------------------------------------

        behavior_color = get_behavior_color(display_label)

        # ---------------------------------------------------------------
        # Risk is NEVER smoothed - only elevated risk gets an outer alert box
        # ---------------------------------------------------------------

        risk = last_frame_risk.get(track_id)

        if (
            risk is not None
            and risk.level.value in ("MEDIUM", "HIGH", "CRITICAL")
            and RISK_BORDER_COLOR_BGR.get(risk.level.value) is not None
        ):
            risk_color = RISK_BORDER_COLOR_BGR[
                risk.level.value
            ]

            cv2_module.rectangle(
                annotated,
                (
                    p1[0] - 3,
                    p1[1] - 3,
                ),
                (
                    p2[0] + 3,
                    p2[1] + 3,
                ),
                risk_color,
                2,
            )

        # ---------------------------------------------------------------
        # ---------------------------------------------------------------
        # PERSON BOUNDING BOX (Clean border & prominent corner accents)
        # ---------------------------------------------------------------

        # 1. Clean bounding box outline
        cv2_module.rectangle(
            annotated,
            p1,
            p2,
            behavior_color,
            2,
            cv2_module.LINE_AA,
        )

        # 2. Prominent corner bracket accents
        box_w = p2[0] - p1[0]
        box_h = p2[1] - p1[1]
        line_w = max(10, min(24, int(box_w * 0.14)))
        line_h = max(10, min(24, int(box_h * 0.14)))
        corner_thickness = 3

        corners = [
            (p1[0], p1[1], 1, 1),
            (p2[0], p1[1], -1, 1),
            (p2[0], p2[1], -1, -1),
            (p1[0], p2[1], 1, -1),
        ]

        for cx, cy, dx, dy in corners:
            cv2_module.line(
                annotated,
                (cx, cy),
                (cx + dx * line_w, cy),
                behavior_color,
                corner_thickness,
                cv2_module.LINE_AA,
            )
            cv2_module.line(
                annotated,
                (cx, cy),
                (cx, cy + dy * line_h),
                behavior_color,
                corner_thickness,
                cv2_module.LINE_AA,
            )

        # ---------------------------------------------------------------
        # CONFIDENCE
        # ---------------------------------------------------------------

        confidence = getattr(
            evidence,
            "cba_confidence",
            None,
        )

        if confidence is None:
            confidence = getattr(
                evidence,
                "detection_confidence",
                None,
            )

        confidence_text = ""

        if confidence is not None:
            try:
                confidence_text = (
                    f" {float(confidence) * 100:.0f}%"
                )
            except (
                TypeError,
                ValueError,
            ):
                confidence_text = ""

        # ---------------------------------------------------------------
        # LABEL
        # ---------------------------------------------------------------

        label_text = (
            f"ID {track_id} | "
            f"{display_label}"
            f"{confidence_text}"
        )

        alert_level = None

        if (
            risk is not None
            and risk.level.value in (
                "HIGH",
                "CRITICAL",
            )
        ):
            alert_level = risk.level.value

            label_text += (
                f" | {alert_level}"
            )

        # ---------------------------------------------------------------
        # TEXT SETTINGS
        # ---------------------------------------------------------------

        font = cv2_module.FONT_HERSHEY_SIMPLEX

        font_scale = 0.44
        font_thickness = 1

        (tw, th), baseline = cv2_module.getTextSize(
            label_text,
            font,
            font_scale,
            font_thickness,
        )

        pad_x = 8
        pad_y = 5

        # ---------------------------------------------------------------
        # LABEL POSITION (Directly anchored to top of person box)
        # ---------------------------------------------------------------

        target_label_x = max(
            4,
            p1[0],
        )

        target_label_y = max(
            th + baseline + pad_y + 4,
            p1[1] - 4,
        )

        if smoother is not None:
            smooth_x, smooth_y = (
                smoother.get_display_label_position(
                    track_id,
                    target_label_x,
                    target_label_y,
                    alpha=0.75,
                )
            )
            label_x = int(round(smooth_x))
            label_y = int(round(smooth_y))
        else:
            label_x = target_label_x
            label_y = target_label_y

        box_x1 = label_x
        box_y1 = (
            label_y
            - th
            - baseline
            - pad_y
        )

        box_x2 = (
            label_x
            + tw
            + pad_x * 2
        )

        box_y2 = (
            label_y
            + pad_y
        )

        # ---------------------------------------------------------------
        # KEEP LABEL INSIDE FRAME
        # ---------------------------------------------------------------

        frame_h, frame_w = annotated.shape[:2]

        if box_x2 >= frame_w:
            shift = (
                box_x2
                - frame_w
                + 5
            )
            box_x1 -= shift
            box_x2 -= shift
            label_x -= shift

        if box_y1 < 2:
            box_y1 = max(
                2,
                p1[1] + 2,
            )
            label_y = (
                box_y1
                + th
                + baseline
                + pad_y
            )
            box_y2 = label_y + pad_y

        # ---------------------------------------------------------------
        # LABEL CARD: Distinct Behavior-Colored Badge
        # ---------------------------------------------------------------

        # Fill badge with behavior's color
        cv2_module.rectangle(
            annotated,
            (box_x1, box_y1),
            (box_x2, box_y2),
            behavior_color,
            -1,
        )

        # Subtle crisp dark outline around badge
        cv2_module.rectangle(
            annotated,
            (box_x1, box_y1),
            (box_x2, box_y2),
            (15, 15, 20),
            1,
            cv2_module.LINE_AA,
        )

        # ---------------------------------------------------------------
        # DYNAMIC HIGH-CONTRAST TEXT (Crisp dark or crisp white)
        # ---------------------------------------------------------------

        b, g, r = behavior_color
        lum = 0.299 * r + 0.587 * g + 0.114 * b
        text_color = (15, 15, 20) if lum > 145 else (255, 255, 255)

        cv2_module.putText(
            annotated,
            label_text,
            (
                label_x + pad_x,
                label_y,
            ),
            font,
            font_scale,
            text_color,
            font_thickness,
            cv2_module.LINE_AA,
        )

        # ---------------------------------------------------------------
        # RISK ALERT UNDERLINE
        # ---------------------------------------------------------------

        if alert_level is not None and RISK_BORDER_COLOR_BGR.get(alert_level) is not None:
            risk_color = RISK_BORDER_COLOR_BGR[
                alert_level
            ]

            cv2_module.rectangle(
                annotated,
                (
                    box_x1,
                    box_y2 + 1,
                ),
                (
                    box_x2,
                    box_y2 + 3,
                ),
                risk_color,
                -1,
            )

    return annotated


def annotate_canonical_frame(
    cv2_module,
    frame,
    canonical_state,
    smoother: Optional[DisplayLabelSmoother] = None,
):
    """
    Draw a CanonicalFrameState onto a video frame.
    Ensures 100% visual consistency between monitoring table and video annotation.
    """
    if canonical_state is None:
        return frame

    tracks = getattr(canonical_state, "tracks", canonical_state) if not isinstance(canonical_state, list) else canonical_state
    video_ts = getattr(canonical_state, "video_time", None)

    class TrackEvidenceWrapper:
        def __init__(self, t):
            self.track_id = t.track_id
            self.stable_label = t.active_behaviors
            self.cba_confidence = t.detection_confidence
            self.detection_confidence = t.tracking_confidence

    class RiskWrapper:
        def __init__(self, level_str, score):
            class LevelEnumWrapper:
                def __init__(self, val):
                    self.value = val
            self.level = LevelEnumWrapper(level_str)
            self.score = score

    evidences = []
    bboxes = {}
    risks = {}
    secondaries = {}

    for t in tracks:
        evidences.append(TrackEvidenceWrapper(t))
        bboxes[t.track_id] = t.bounding_box
        risks[t.track_id] = RiskWrapper(t.risk_level, t.risk_score)
        secondaries[t.track_id] = t.secondary_behaviors

    return annotate_frame(
        cv2_module=cv2_module,
        frame=frame,
        evidences=evidences,
        last_frame_bboxes=bboxes,
        last_frame_risk=risks,
        secondary_behaviors=secondaries,
        smoother=smoother,
        video_ts=video_ts,
    )



# ---------------------------------------------------------------------------
# WEBSOCKET FRAME ENCODER
# ---------------------------------------------------------------------------

def encode_frame_to_base64_jpeg(
    cv2_module,
    frame,
    quality: int = 60,
) -> Optional[str]:
    """
    Encode a frame as a base64 JPEG data URL.

    Returns None on encode failure.

    A broken frame must never crash the processing loop.
    """

    try:

        ok, buf = cv2_module.imencode(
            ".jpg",
            frame,
            [
                int(
                    cv2_module.IMWRITE_JPEG_QUALITY
                ),
                quality,
            ],
        )

        if not ok:
            return None

        return (
            "data:image/jpeg;base64,"
            + base64.b64encode(
                buf.tobytes()
            ).decode("ascii")
        )

    except Exception:
        return None
