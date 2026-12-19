from __future__ import annotations

import asyncio
import base64
import datetime as dt
import threading
import time

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from pydantic import BaseModel
from sqlalchemy.orm import Session

from backend.api.rag_routes import generate_rag_explanation
from backend.auth.dependencies import get_current_user
from backend.config.settings import settings, ANALYSIS_PROFILE_PRESETS
from backend.database.models import MonitoringSession, RiskEvent, User
from backend.database.session import get_db
from backend.inference.schemas import SessionMode
from backend.services.live_session_manager import live_sessions
from backend.services.model_loader import ModelNotAvailableError, build_pose_primary_components
from backend.services.pose_primary_orchestrator import PosePrimarySessionOrchestrator
from backend.services.evidence_capture import save_event_snapshot
from backend.services.ws_manager import get_main_loop, manager as ws_manager

router = APIRouter(prefix="/live", tags=["live-camera"])

# One processing lock per live session. The orchestrator keeps tracking and temporal state, so two
# frames must never be processed at the same time (that caused out-of-order labels and stalls).
# If a frame arrives while another is still being processed it is DROPPED, never queued: for a live
# feed the newest frame is the only one worth analysing.
_frame_locks: dict[str, threading.Lock] = {}

# Live scheduling. The batch/video presets (pose every 2-3 frames, objects every 5-8 frames) assume 25-30
# frames per second. A live client only sends as many frames as the server can finish, so every frame it
# does send gets a pose pass, and the slower object detector runs on every Nth frame.
from backend.services.live_tuning import (  # noqa: E402
    LIVE_PROFILES, ConfirmedObjectDetector, configure_live_orchestrator, lower_process_priority, restore_process_priority,
    pace_to_frame_rate as _pace_to_frame_rate,
)


class LiveFramePayload(BaseModel):
    image_base64: str  # a single JPEG/PNG frame, base64-encoded (data URL prefix optional)


def _decode_frame(image_base64: str):
    """Decodes a base64 image into a real OpenCV BGR array — never
    fabricates detections from an undecodable payload; raises so the
    caller can fail clearly instead of silently skipping a broken frame
    forever."""
    import cv2
    import numpy as np

    if "," in image_base64 and image_base64.strip().startswith("data:"):
        image_base64 = image_base64.split(",", 1)[1]
    raw = base64.b64decode(image_base64)
    arr = np.frombuffer(raw, dtype="uint8")
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError("Could not decode image — not a valid JPEG/PNG frame")
    return frame


@router.post("/{session_id}/start")
def start_live_session(
    session_id: str, with_cba: bool = False,
    db: Session = Depends(get_db), current_user: User = Depends(get_current_user),
):
    """Prepares a session for live-camera frame-by-frame processing —
    loads real models once (fails clearly if unavailable) and caches a
    single orchestrator instance so tracking/temporal state persists across
    the individual frame POSTs that follow."""
    session = db.query(MonitoringSession).filter(MonitoringSession.id == session_id).first()
    if session is None or session.teacher_id != current_user.id:
        raise HTTPException(status_code=404, detail="Session not found")
    if live_sessions.is_active(session_id):
        raise HTTPException(status_code=409, detail="Live session already active for this session_id")

    profile = session.analysis_profile or settings.analysis_profile
    live_cfg = LIVE_PROFILES.get(profile, LIVE_PROFILES["balanced_cpu"])
    try:
        pose_profile = "fast_cpu" if (settings.live_fast_pose_on_cpu and settings.inference_device == "cpu") else profile
        # Only the pose model is swapped; the object (phone/laptop) detector stays what the chosen profile uses.
        # Live always uses the standard object model: the "fast" object model missed phones.
        tracker, classifier, object_detector = build_pose_primary_components(with_cba=with_cba, with_od=True, profile="balanced_cpu" if profile == "fast_cpu" else profile, pose_profile=pose_profile)
        if object_detector is not None:
            object_detector.imgsz = live_cfg["od_imgsz"]
            # Let weak boxes through the detector; ConfirmedObjectDetector decides what to trust (phones from 0.22,
            # other classes from 0.30, weak ones only when seen again nearby).
            object_detector.confidence_threshold = min(object_detector.confidence_threshold, 0.22)
            object_detector.phone_confidence_threshold = min(object_detector.phone_confidence_threshold, 0.22)
            object_detector = ConfirmedObjectDetector(object_detector)
    except ModelNotAvailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    loop = get_main_loop()

    def on_canonical_frame(canonical_state):
        ws_manager.broadcast_threadsafe(loop, session_id, canonical_state.to_ws_message())

    def on_event_persisted(event: RiskEvent):
        ws_manager.broadcast_threadsafe(loop, session_id, {
            "type": "alert",
            "event_id": event.id, "track_id": event.stable_track_id,
            "risk_level": event.risk_level, "peak_score": event.peak_score,
            "reasons": event.reasons,
            "start_video_ts": event.start_video_ts, "end_video_ts": event.end_video_ts,
            "rag_explanation": event.rag_explanation,
            "has_evidence": event.has_evidence,
        })

    def crop_fn(frame, bbox):
        import cv2
        from PIL import Image
        h, w = frame.shape[:2]
        x1, y1 = max(0, int(bbox.x1)), max(0, int(bbox.y1))
        x2, y2 = min(w, int(bbox.x2)), min(h, int(bbox.y2))
        if x2 <= x1 or y2 <= y1:
            return None
        crop_bgr = frame[y1:y2, x1:x2]
        return Image.fromarray(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB))

    def snapshot_fn(frame, event, bboxes):
        import cv2
        return save_event_snapshot(
            cv2, frame, event, bboxes,
            evidence_dir=settings.evidence_dir, session_id=session_id,
        )

    orchestrator = PosePrimarySessionOrchestrator(
        db=db, session_id=session_id, tracker=tracker, mode=SessionMode(session.mode),
        classifier=classifier, object_detector=object_detector,
        crop_fn=crop_fn if classifier is not None else None,
        rag_generate_fn=generate_rag_explanation,
        on_canonical_frame=on_canonical_frame,
        on_event_persisted=on_event_persisted,
        snapshot_fn=snapshot_fn,
        pose_interval=live_cfg["pose_interval"],
        object_detection_interval=live_cfg["object_detection_interval"],
        inference_max_dimension=live_cfg["inference_max_dimension"],
    )
    # Live-only behaviour: rule windows in seconds, face-based head turn, raised hand at chin/above shoulder, eye closure.
    try:
        configure_live_orchestrator(orchestrator, object_detector, profile)
    except Exception:  # noqa: BLE001 - tuning is best effort, never block the session
        pass
    _frame_locks[session_id] = threading.Lock()
    live_sessions.register(session_id, orchestrator)
    lower_process_priority()   # browser and webcam driver always get the CPU first (see live_tuning)
    from backend.services.frame_annotation import DisplayLabelSmoother
    orchestrator.display_smoother = DisplayLabelSmoother(min_hold_seconds=settings.display_label_min_hold_seconds, mode=SessionMode(session.mode))

    return {"session_id": session_id, "status": "LIVE_STARTED", "websocket_url": f"/ws/sessions/{session_id}"}


@router.post("/{session_id}/frame")
def process_live_frame(
    session_id: str, payload: LiveFramePayload,
    current_user: User = Depends(get_current_user),
):
    orchestrator = live_sessions.get(session_id)
    if orchestrator is None:
        raise HTTPException(status_code=404, detail="No active live session — call /live/{id}/start first")

    try:
        frame = _decode_frame(payload.image_base64)
    except Exception as exc:  # noqa: BLE001 — any decode failure must be a clear 422, not a crash
        raise HTTPException(status_code=422, detail=f"Could not decode frame: {exc}")

    import cv2

    lock = _frame_locks.get(session_id)
    if lock is None or not lock.acquire(blocking=False):
        return {"busy": True, "dropped": True}
    try:
        frame_index = live_sessions.next_frame_index(session_id)
        video_ts = time.monotonic()
        _pace_to_frame_rate(orchestrator, video_ts)
        evidences = orchestrator.process_frame(
            frame=frame, frame_index=frame_index, video_timestamp=video_ts, device=settings.inference_device,
        )
    finally:
        lock.release()

    from backend.services.frame_annotation import annotate_canonical_frame, encode_frame_to_base64_jpeg
    canonical_state = orchestrator.last_canonical_frame
    annotated = annotate_canonical_frame(
        cv2, frame, canonical_state,
        smoother=getattr(orchestrator, "display_smoother", None),
    )
    data_url = encode_frame_to_base64_jpeg(cv2, annotated)
    if data_url is not None:
        loop = get_main_loop()
        ws_manager.broadcast_threadsafe(loop, session_id, {
            "type": "annotated_frame", "frame_index": frame_index, "video_ts": video_ts, "image": data_url,
        })

    return {
        "frame_index": frame_index,
        "tracks_detected": len(evidences),
    }



@router.post("/{session_id}/frame-fast")
def process_live_frame_fast(
    session_id: str, file: UploadFile = File(...),
    current_user: User = Depends(get_current_user),
):
    """Low-latency live path. Takes a raw JPEG (no base64), runs the same pose-primary pipeline and returns
    the tracks as JSON (normalised boxes + labels). It does NOT draw or JPEG-encode an annotated frame: the
    browser draws the labels over its own live camera video, so the picture never waits for the model."""
    orchestrator = live_sessions.get(session_id)
    if orchestrator is None:
        raise HTTPException(status_code=404, detail="No active live session - call /live/{id}/start first")
    import cv2
    import numpy as np

    raw = file.file.read(8 * 1024 * 1024 + 1)
    if not raw or len(raw) > 8 * 1024 * 1024:
        raise HTTPException(status_code=422, detail="Frame is empty or larger than 8 MB")
    frame = cv2.imdecode(np.frombuffer(raw, dtype="uint8"), cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(status_code=422, detail="Could not decode frame - not a valid JPEG/PNG")

    lock = _frame_locks.get(session_id)
    if lock is None or not lock.acquire(blocking=False):
        return {"busy": True, "dropped": True}
    started = time.perf_counter()
    try:
        frame_index = live_sessions.next_frame_index(session_id)
        _pace_to_frame_rate(orchestrator, time.monotonic())
        orchestrator.process_frame(
            frame=frame, frame_index=frame_index, video_timestamp=time.monotonic(), device=settings.inference_device,
        )
        state = orchestrator.last_canonical_frame
    finally:
        lock.release()

    h, w = frame.shape[:2]
    tracks = []
    live_inst = getattr(orchestrator, "last_live_instant", None) or {}
    for t in (state.tracks if state else []):
        b = t.bounding_box
        if b is None:
            continue
        inst = live_inst.get(t.track_id)
        tracks.append({
            "track_id": t.track_id, "label": t.active_behaviors,
            "behaviors": list(inst.behaviors) if inst is not None else [t.active_behaviors],
            "risk_level": t.risk_level,
            "risk_score": round(float(t.risk_score), 3), "confidence": round(float(t.detection_confidence), 3),
            "box": [round(b.x1 / w, 4), round(b.y1 / h, 4), round(b.x2 / w, 4), round(b.y2 / h, 4)],
            "pose_stale": bool((t.stale_detection_flags or {}).get("pose_stale")),
            "dbg": (getattr(orchestrator, "last_live_debug", None) or {}).get(t.track_id),
        })
    stages = {k: round(float(v), 1) for k, v in ((state.profiling_metrics if state else None) or {}).items()
              if k in ("pose_inference_ms", "object_inference_ms", "tracking_ms", "behavior_processing_ms", "database_persistence_ms")}
    od_debug = getattr(getattr(orchestrator, "object_detector", None), "last_debug", None)
    return {"frame_index": frame_index, "frame_size": [w, h], "tracks": tracks, "stages": stages, "od_debug": od_debug,
            "process_ms": round((time.perf_counter() - started) * 1000.0, 1)}


@router.post("/{session_id}/stop")
def stop_live_session(
    session_id: str, db: Session = Depends(get_db), current_user: User = Depends(get_current_user),
):
    session = db.query(MonitoringSession).filter(MonitoringSession.id == session_id).first()
    if session is None or session.teacher_id != current_user.id:
        raise HTTPException(status_code=404, detail="Session not found")

    orchestrator = live_sessions.end(session_id)
    if orchestrator is None:
        raise HTTPException(status_code=404, detail="No active live session for this session_id")
    if not getattr(live_sessions, "_orchestrators", None):
        restore_process_priority()   # no live session left

    # Wait for a frame that is still being processed before closing the events.
    lock = _frame_locks.pop(session_id, None)
    if lock is not None:
        lock.acquire(timeout=10)
    orchestrator.finalize(final_timestamp=time.monotonic())
    session.status = "COMPLETED"
    session.ended_at = dt.datetime.utcnow()
    db.commit()

    loop = get_main_loop()
    ws_manager.broadcast_threadsafe(loop, session_id, {"type": "completed", "session_id": session_id})

    return {"session_id": session_id, "status": "COMPLETED"}
