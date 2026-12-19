"""
Stabilizes per-person identity on top of raw ByteTrack IDs.

ByteTrack (backend/inference/tracking.py) is motion/IOU-based only — it has
no appearance/re-identification model. Any occlusion, confidence dip, or
brief exit-and-return longer than its own internal track_buffer causes it
to mint a BRAND NEW track_id for the same physical person. Two real,
observed consequences of this:

1. Displayed IDs look inconsistent/non-sequential (1, 12, 26, ...) because
   the raw ID is a never-reused global counter that climbs every time ANY
   track — new or re-detected — is created.
2. Worse: every temporal-state store in this pipeline (pose_primary's
   label debounce, temporal_risk's rolling window, EventEngine's
   persistence tracking) is keyed by track_id, so an ID switch silently
   resets a student's accumulated evidence — a genuinely persisting
   "Looking Away" can fail to ever cross the event threshold if the ID
   switches partway through.

This module does NOT reimplement tracking or add an appearance/ReID model
(out of scope for a "smallest fix" — see IMPLEMENTATION_STATUS.md). It's a
deliberately simple, explainable heuristic: when a new raw track_id
appears, check whether a *recently lost* stable identity's last-known
bounding box is spatially close enough, within a short grace period, to
plausibly be the same person continuing — if so, reuse that identity
instead of minting a new one. Outside the grace window or match distance,
it correctly treats it as a new person; it never claims certainty it
doesn't have.

NOTE on identity cardinality: this module always returns a stable id
immediately, on the very first frame a raw id is seen — it does NOT decide
whether that identity is "confirmed" enough to be treated as a real,
countable student. That gate lives one layer up, in
PosePrimarySessionOrchestrator (see its _pending_confirmation /
_confirmed_stable_ids), which only creates a persisted Track row (the
thing Student Table / Alerts / Reports / session-student-count all read)
after a stable id has been seen for identity_min_confirmation_frames
consecutive frames. That separation is intentional: a spurious one-frame
detection (a duplicate/ghost box, a confidence flicker) still gets a
stable id here so its evidence isn't silently dropped if it turns out to
be real, but never becomes a permanent phantom student if it isn't.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Dict, Optional

if TYPE_CHECKING:
    from backend.inference.schemas import BoundingBox  # only for type hints — no runtime dependency, duck-typed on .x1/.y1/.x2/.y2

logger = logging.getLogger("eduguard.identity_resolver")


def _center(bbox: BoundingBox) -> tuple:
    return ((bbox.x1 + bbox.x2) / 2.0, (bbox.y1 + bbox.y2) / 2.0)


def _diagonal(bbox: BoundingBox) -> float:
    return math.hypot(bbox.x2 - bbox.x1, bbox.y2 - bbox.y1)


def _center_distance(a: BoundingBox, b: BoundingBox) -> float:
    ax, ay = _center(a)
    bx, by = _center(b)
    return math.hypot(ax - bx, ay - by)


@dataclass
class _LostIdentity:
    stable_id: str
    last_bbox: BoundingBox
    lost_at: float


class TrackIdentityResolver:
    """One instance per session (per PosePrimarySessionOrchestrator). Not
    thread-safe — same single-threaded-per-session assumption the rest of
    the orchestrator already makes.

    grace_period_seconds: how long a lost identity stays eligible for
    re-matching before it's considered gone for good — i.e. any
    reappearance after this is honestly treated as a new person, not
    guessed at.
    max_center_distance_ratio: how far (relative to the lost track's own
    bbox diagonal) a new detection's center may be from the lost track's
    last known center to still count as "plausibly the same person".
    Kept conservative on purpose: a false merge (silently combining two
    different students into one identity) is worse than a missed merge
    (which just costs a display-only new ID, the pre-existing behavior).
    """

    def __init__(self, grace_period_seconds: float = 8.0, max_center_distance_ratio: float = 0.6):
        self.grace_period_seconds = grace_period_seconds
        self.max_center_distance_ratio = max_center_distance_ratio
        self._raw_to_stable: Dict[str, str] = {}
        self._stable_last_bbox: Dict[str, BoundingBox] = {}
        self._lost: Dict[str, _LostIdentity] = {}  # keyed by the raw_id that just disappeared
        self._next_display_number = 1
        self._seen_this_frame: set = set()

    def resolve(self, raw_track_id: str, bbox: "BoundingBox", timestamp: float, frame_index: Optional[int] = None) -> str:
        """Call once per currently-visible detection, every frame. Returns
        the STABLE id to use everywhere downstream instead of raw_track_id.

        Logs one line per call in the exact form requested for diagnosing
        identity-cardinality issues:
        frame | raw_track_id | stable_id | center | matched_existing | new_identity
        so a real reproduction run can show exactly where an extra stable
        identity was minted and why (or why a re-match failed)."""
        self._seen_this_frame.add(raw_track_id)
        center = _center(bbox)

        if raw_track_id not in self._raw_to_stable and raw_track_id in self._lost:
            # The very same tracker id came back after a short gap: it is the same person.
            stable_id = self._lost.pop(raw_track_id).stable_id
            self._raw_to_stable[raw_track_id] = stable_id
            self._stable_last_bbox[stable_id] = bbox
            return stable_id

        if raw_track_id in self._raw_to_stable:
            stable_id = self._raw_to_stable[raw_track_id]
            self._stable_last_bbox[stable_id] = bbox
            logger.debug(
                "frame=%s raw_track_id=%s stable_id=%s center=%s matched_existing=True new_identity=False",
                frame_index, raw_track_id, stable_id, center,
            )
            return stable_id

        best_match_raw_id: Optional[str] = None
        best_ratio: Optional[float] = None
        for lost_raw_id, lost in self._lost.items():
            if timestamp - lost.lost_at > self.grace_period_seconds:
                continue  # expired — handled in end_frame's cleanup, just skip here
            diagonal = _diagonal(lost.last_bbox)
            if diagonal <= 0:
                continue
            ratio = _center_distance(lost.last_bbox, bbox) / diagonal
            if ratio <= self.max_center_distance_ratio and (best_ratio is None or ratio < best_ratio):
                best_ratio = ratio
                best_match_raw_id = lost_raw_id

        if best_match_raw_id is not None:
            stable_id = self._lost.pop(best_match_raw_id).stable_id
            logger.debug(
                "frame=%s raw_track_id=%s stable_id=%s center=%s matched_existing=True new_identity=False "
                "(re-linked from lost raw_track_id=%s, distance_ratio=%.3f)",
                frame_index, raw_track_id, stable_id, center, best_match_raw_id, best_ratio,
            )
        else:
            stable_id = str(self._next_display_number)
            self._next_display_number += 1
            logger.debug(
                "frame=%s raw_track_id=%s stable_id=%s center=%s matched_existing=False new_identity=True "
                "(no lost identity within grace_period_seconds=%.1f / max_center_distance_ratio=%.2f)",
                frame_index, raw_track_id, stable_id, center, self.grace_period_seconds, self.max_center_distance_ratio,
            )

        self._raw_to_stable[raw_track_id] = stable_id
        self._stable_last_bbox[stable_id] = bbox
        return stable_id

    def begin_frame(self, present_raw_ids, timestamp: float) -> None:
        """Call once per frame BEFORE resolve(), with every raw id detected in this frame. An id that vanished is moved to
        the lost list first, so a replacement id appearing in the SAME frame (the usual ByteTrack id switch) can be
        re-linked to it. Without this the old id was only marked lost after the new one had already been given a new
        identity, so a same-frame switch always created an extra student."""
        present = set(present_raw_ids)
        for raw_id in list(self._raw_to_stable.keys()):
            if raw_id not in present:
                stable_id = self._raw_to_stable.pop(raw_id)
                self._lost[raw_id] = _LostIdentity(
                    stable_id=stable_id, last_bbox=self._stable_last_bbox[stable_id], lost_at=timestamp,
                )

    def end_frame(self, timestamp: float) -> None:
        """Call once per frame, after resolving every detection in it. Any
        raw id that was mapped but not seen this frame starts its grace
        period now; anything already past its grace period is dropped for
        good (never resurrected later, however close a future match looks —
        that would be guessing, not re-identifying)."""
        for raw_id in list(self._raw_to_stable.keys()):
            if raw_id not in self._seen_this_frame:
                stable_id = self._raw_to_stable.pop(raw_id)
                self._lost[raw_id] = _LostIdentity(
                    stable_id=stable_id, last_bbox=self._stable_last_bbox[stable_id], lost_at=timestamp,
                )
        for lost_raw_id in [rid for rid, lost in self._lost.items() if timestamp - lost.lost_at > self.grace_period_seconds]:
            del self._lost[lost_raw_id]
        self._seen_this_frame = set()
