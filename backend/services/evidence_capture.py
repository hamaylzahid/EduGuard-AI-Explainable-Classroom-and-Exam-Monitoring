"""
Real evidence-frame capture for persisted risk events (addresses the
explicit requirement: "the teacher should see the actual evidence
associated with that event ... do NOT use random frames, fake student
images, placeholder evidence presented as real").

Draws directly on the SAME frame the orchestrator was processing at the
moment the alert triggered, using the SAME bbox data the pipeline already
computed that frame (backend/services/pose_primary_orchestrator.py's
last_frame_bboxes) — never a second/divergent detection pass, never an
unrelated frame. `cv2_module` is passed in rather than imported at module
load time so this module's pure path-building logic can be imported (and
unit-tested) without opencv installed.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, Optional

logger = logging.getLogger("eduguard.services.evidence_capture")

RISK_BORDER_COLOR_BGR = {
    "MEDIUM": (0, 200, 255),
    "HIGH": (0, 100, 255),
    "CRITICAL": (0, 0, 255),
}


def build_evidence_path(evidence_dir: str, session_id: str, event) -> Path:
    """Deterministic file path for a given event's evidence snapshot —
    pure/no I/O, so it's easy to unit test and to reconstruct for serving."""
    end_ms = int(round(event.end_time * 1000))
    filename = f"{event.track_id}_{end_ms}_{event.event_id}.jpg"
    return Path(evidence_dir) / session_id / filename


def save_event_snapshot(
    cv2_module,
    frame,
    event,
    bboxes: Dict[str, object],
    evidence_dir: str,
    session_id: str,
) -> Optional[str]:
    """Saves a real annotated snapshot of the frame that was being processed
    when this alert triggered, cropped/marked around the flagged track's real
    bbox for that frame. Returns the saved file path, or None (never raises,
    never fabricates a substitute image) if the frame or bbox isn't usable.

    This intentionally only ever draws data the caller already computed for
    this exact frame — it does not run inference itself.
    """
    if frame is None:
        return None
    try:
        annotated = frame.copy()
        bbox = bboxes.get(event.track_id)
        color = RISK_BORDER_COLOR_BGR.get(
            event.risk_level.value if hasattr(event.risk_level, "value") else str(event.risk_level),
            (0, 0, 255),
        )
        if bbox is not None:
            p1 = (int(bbox.x1), int(bbox.y1))
            p2 = (int(bbox.x2), int(bbox.y2))
            cv2_module.rectangle(annotated, p1, p2, color, 3)
            level = event.risk_level.value if hasattr(event.risk_level, "value") else str(event.risk_level)
            label = f"Student {event.track_id} - {level} RISK EVENT"
            text_y = max(20, p1[1] - 10)
            cv2_module.putText(
                annotated, label, (p1[0], text_y),
                cv2_module.FONT_HERSHEY_SIMPLEX, 0.6, color, 2,
            )
        # If we don't have a bbox for this track this exact frame, we still
        # save the raw frame (real, unaltered) rather than fabricating a box
        # — the teacher sees the true frame at the alert's triggering timestamp.

        path = build_evidence_path(evidence_dir, session_id, event)
        path.parent.mkdir(parents=True, exist_ok=True)
        ok, buf = cv2_module.imencode(".jpg", annotated, [int(cv2_module.IMWRITE_JPEG_QUALITY), 88])
        if not ok:
            return None
        path.write_bytes(buf.tobytes())
        return str(path)
    except Exception as exc:  # noqa: BLE001 — evidence capture must never break event persistence
        logger.warning("Evidence snapshot capture failed for event on track %s: %s", event.track_id, exc)
        return None
