from __future__ import annotations

import asyncio
import datetime as dt
import logging
import threading
import time
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from backend.api.rag_routes import generate_rag_explanation
from backend.auth.dependencies import get_current_user
from backend.config.settings import settings, ANALYSIS_PROFILE_PRESETS
from backend.database.models import MonitoringSession, RiskEvent, User
from backend.database.session import SessionLocal, get_db
from backend.inference.schemas import SessionMode
from backend.services.model_loader import ModelNotAvailableError, build_pose_primary_components
from backend.services.pose_primary_orchestrator import PosePrimarySessionOrchestrator
from backend.services.frame_annotation import annotate_frame, encode_frame_to_base64_jpeg, DisplayLabelSmoother
from backend.services.evidence_capture import save_event_snapshot
from backend.services.ws_manager import get_main_loop, manager as ws_manager

router = APIRouter(prefix="/videos", tags=["videos-pose-primary"])
logger = logging.getLogger("eduguard.api.pose_primary_video_routes")


def _run_processing_in_background(
    session_id: str, video_path: str, mode: SessionMode,
    tracker, classifier, object_detector, loop: asyncio.AbstractEventLoop,
):
    """Runs entirely in a separate thread with its OWN database session --
    the request-scoped `db` from the HTTP handler is closed once the
    response returns and must never be reused here. Broadcasts progress via
    ws_manager.broadcast_threadsafe(loop, ...), scheduling delivery back
    onto the main asyncio event loop rather than awaiting directly from
    this thread."""
    db = SessionLocal()
    orchestrator = None
    try:
        stored_session = db.query(MonitoringSession).filter(MonitoringSession.id == session_id).first()
        profile_cfg = ANALYSIS_PROFILE_PRESETS.get(
            (stored_session.analysis_profile if stored_session else None) or settings.analysis_profile,
            ANALYSIS_PROFILE_PRESETS["balanced_cpu"],
        )
        import cv2
        from PIL import Image

        def crop_fn(frame, bbox):
            h, w = frame.shape[:2]
            x1, y1 = max(0, int(bbox.x1)), max(0, int(bbox.y1))
            x2, y2 = min(w, int(bbox.x2)), min(h, int(bbox.y2))
            if x2 <= x1 or y2 <= y1:
                return None
            crop_bgr = frame[y1:y2, x1:x2]
            return Image.fromarray(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB))

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            ws_manager.broadcast_threadsafe(loop, session_id, {"type": "error", "detail": "Could not open video file"})
            return
        fps = cap.get(cv2.CAP_PROP_FPS) or 0
        if fps <= 0:
            cap.release()
            ws_manager.broadcast_threadsafe(loop, session_id, {"type": "error", "detail": "Video reports invalid FPS"})
            return

        # Complete annotated output video — mp4v is tried FIRST because it is
        # a pure-software codec built into every OpenCV Windows/Linux build and
        # requires no external library (libopenh264 is NOT present on this
        # machine — trying avc1/H264 first caused the VideoWriter to fail
        # entirely and fall through to None). avc1/H264 are kept as second/third
        # attempts so future builds with the H.264 codec get browser-native video.
        frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
        frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
        output_dir = Path(settings.output_video_dir) / session_id
        output_dir.mkdir(parents=True, exist_ok=True)
        writer = None
        output_video_path = None
        for fourcc_name, ext in (
            ("mp4v", "mp4"),    # always available — pure-software, no external lib
            ("XVID", "avi"),    # universal fallback
            ("avc1", "mp4"),    # browser-native H.264 if libopenh264 is present
            ("H264", "mp4"),    # alias used by some OpenCV builds
            ("VP80", "webm"),   # libvpx fallback
            ("VP90", "webm"),   # VP9 fallback
        ):
            candidate_path = str(output_dir / f"output.{ext}")
            candidate_writer = cv2.VideoWriter(
                candidate_path, cv2.VideoWriter_fourcc(*fourcc_name), fps, (frame_width, frame_height),
            )
            if candidate_writer.isOpened():
                writer = candidate_writer
                output_video_path = candidate_path
                logger.info("Output video writer opened with fourcc=%s at %s", fourcc_name, candidate_path)
                break
            candidate_writer.release()
        if writer is None:
            logger.warning(
                "No working VideoWriter codec found — proceeding WITHOUT an output video for session %s. "
                "Live processing/events/table are unaffected; only results playback will be unavailable.",
                session_id,
            )

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0

        def on_canonical_frame(canonical_state):
            ws_manager.broadcast_threadsafe(loop, session_id, canonical_state.to_ws_message())

        def snapshot_fn(frame, event, bboxes):
            return save_event_snapshot(
                cv2, frame, event, bboxes,
                evidence_dir=settings.evidence_dir, session_id=session_id,
            )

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

        display_smoother = DisplayLabelSmoother(min_hold_seconds=settings.display_label_min_hold_seconds, mode=mode)

        orchestrator = PosePrimarySessionOrchestrator(
            db=db, session_id=session_id, tracker=tracker, mode=mode,
            classifier=classifier, object_detector=object_detector,
            crop_fn=crop_fn if classifier is not None else None,
            # RAG/LLM calls are skipped during video processing — they block
            # the frame loop for up to LLM_TIMEOUT_SECONDS per event.
            # The deterministic explanation (already written before the RAG
            # hook is called) is fully sufficient for alerts; RAG enrichment
            # is not regenerated here because the session is not live.
            rag_generate_fn=None,
            on_canonical_frame=None,  # suppress per-frame WS JSON overhead; progress pings sent below
            on_event_persisted=on_event_persisted,
            snapshot_fn=snapshot_fn,
            pose_interval=profile_cfg["pose_interval"],
            object_detection_interval=profile_cfg["object_detection_interval"],
            inference_max_dimension=profile_cfg["inference_max_dimension"],
            enable_half_precision=settings.enable_half_precision,
            db_batch_size=settings.db_batch_size,
        )

        from backend.services.frame_annotation import annotate_canonical_frame

        # -------------------------------------------------------------------
        # MODEL WARM-UP — eliminates the 20-40s JIT-trace delay on frame 0
        # -------------------------------------------------------------------
        # YOLO's very first predict/track call does PyTorch JIT tracing,
        # internal buffer allocation, and NumPy/tensor warm-up. On CPU this
        # routinely costs 20-40s for the first frame and <3s for all others.
        # Running both models on a tiny dummy frame here eats that cost
        # BEFORE the main loop so every real frame processes at the steady-
        # state speed. The dummy result is discarded — no DB writes, no events.
        try:
            import numpy as np
            _dummy = np.zeros((64, 64, 3), dtype="uint8")
            logger.info("Session %s: warming up pose model…", session_id)
            tracker.track(_dummy, device=settings.inference_device,
                          max_dimension=profile_cfg["inference_max_dimension"], half=False)
            if object_detector is not None:
                logger.info("Session %s: warming up OD model…", session_id)
                object_detector.detect(_dummy, device=settings.inference_device)
            logger.info("Session %s: models warmed up — starting main loop", session_id)
        except Exception as _wu_exc:
            logger.warning("Session %s: warm-up failed (non-fatal): %s", session_id, _wu_exc)

        frame_index = 0
        last_ts = 0.0
        t_pipeline_start = time.perf_counter()
        timing_totals = {
            "decode_ms": 0.0, "pose_ms": 0.0, "object_ms": 0.0,
            "tracking_ms": 0.0, "behavior_ms": 0.0, "db_ms": 0.0,
            "annotation_ms": 0.0, "encoding_ms": 0.0,
        }


        try:
            while True:
                t_decode = time.perf_counter()
                ret, frame = cap.read()
                timing_totals["decode_ms"] += (time.perf_counter() - t_decode) * 1000.0
                if not ret:
                    # Detect silent decode failure on first frame — happens when
                    # OpenCV can open the container (isOpened=True, FPS readable)
                    # but cannot decode the actual codec (e.g. HEVC/H.265 from
                    # iPhone, AV1, or VP9 on a Windows build without those codecs).
                    if frame_index == 0:
                        logger.error(
                            "Session %s: cap.read() failed on frame 0 — video container opened "
                            "but codec cannot be decoded. Try re-encoding the source video to H.264 MP4.",
                            session_id,
                        )
                        ws_manager.broadcast_threadsafe(loop, session_id, {
                            "type": "error",
                            "detail": (
                                "Video file cannot be decoded by the backend (codec not supported). "
                                "Please re-encode your video to H.264 MP4 and upload again. "
                                "Quick fix: open in VLC → Media → Convert/Save → select H.264 MP4."
                            ),
                        })
                    break

                video_ts = frame_index / fps
                last_ts = video_ts

                orchestrator.process_frame(
                    frame=frame,
                    frame_index=frame_index,
                    video_timestamp=video_ts,
                    device=settings.inference_device,
                )
                latest_metrics = getattr(orchestrator.last_canonical_frame, "profiling_metrics", {}) or {}
                timing_totals["pose_ms"] += float(latest_metrics.get("pose_inference_ms", 0.0) or 0.0)
                timing_totals["object_ms"] += float(latest_metrics.get("object_inference_ms", 0.0) or 0.0)
                timing_totals["tracking_ms"] += float(latest_metrics.get("tracking_ms", 0.0) or 0.0)
                timing_totals["behavior_ms"] += float(latest_metrics.get("behavior_processing_ms", 0.0) or 0.0)
                timing_totals["db_ms"] += float(latest_metrics.get("database_persistence_ms", 0.0) or 0.0)

                # Annotate only when the output video writer is active.
                # No JPEG encode / WebSocket preview during processing —
                # the full annotated video is the deliverable, not the live stream.
                if writer is not None:
                    try:
                        t_annotation = time.perf_counter()
                        canonical_state = orchestrator.last_canonical_frame
                        annotated_frame = annotate_canonical_frame(
                            cv2, frame, canonical_state, smoother=display_smoother
                        )
                        out_frame = annotated_frame
                        if out_frame.shape[1] != frame_width or out_frame.shape[0] != frame_height:
                            out_frame = cv2.resize(out_frame, (frame_width, frame_height))
                        timing_totals["annotation_ms"] += (time.perf_counter() - t_annotation) * 1000.0
                        t_encode = time.perf_counter()
                        writer.write(out_frame)
                        timing_totals["encoding_ms"] += (time.perf_counter() - t_encode) * 1000.0
                    except Exception as exc:
                        logger.warning("Output-video frame write failed at frame %s: %s", frame_index, exc)

                # Lightweight progress ping every 50 frames — type='frame_update'
                # matches the frontend upload-mode handler (dashboard.html handleWsMessage)
                if frame_index >= 0:
                    elapsed = time.perf_counter() - t_pipeline_start
                    cur_fps = frame_index / max(0.001, elapsed)
                    progress_pct = (frame_index / total_frames * 100.0) if total_frames > 0 else 0.0
                    logger.info(
                        "Session %s progress: frame %d/%d (%.1f%%) — %.1f FPS",
                        session_id, frame_index, total_frames,
                        progress_pct, cur_fps,
                    )
                    ws_manager.broadcast_threadsafe(loop, session_id, {
                        "type": "frame_update",   # matches frontend upload-mode handler
                        "analysis_profile": stored_session.analysis_profile if stored_session else "balanced_cpu",
                        "frame_index": frame_index,
                        "progress": round(progress_pct, 1),
                        "fps": round(cur_fps, 1),
                        "tracks": [
                            {"track_id": t.track_id, "behavior": t.active_behaviors,
                             "risk_level": t.risk_level}
                            for t in (getattr(orchestrator.last_canonical_frame, "tracks", []) or [])
                        ],
                    })

                frame_index += 1
        finally:
            cap.release()
            if writer is not None:
                writer.release()
                # ---------------------------------------------------------------
                # ffmpeg H.264 re-encode — makes the output video browser-playable.
                # mp4v (MPEG-4 Part 2) is not natively supported by Chrome/Edge on
                # Windows. If ffmpeg is installed we re-encode to H.264 silently;
                # the mp4v source is kept as a fallback if ffmpeg is absent.
                # ---------------------------------------------------------------
                if output_video_path is not None and Path(output_video_path).exists():
                    try:
                        import subprocess
                        h264_path = str(output_dir / "output_h264.mp4")
                        t_ffmpeg = time.perf_counter()
                        ffmpeg_result = subprocess.run(
                            [
                                "ffmpeg", "-y", "-i", output_video_path,
                                "-c:v", "libx264", "-preset", "ultrafast",
                                "-crf", "23", "-movflags", "+faststart",
                                "-an",          # no audio track needed
                                h264_path,
                            ],
                            capture_output=True, timeout=300,
                        )
                        timing_totals["encoding_ms"] += (time.perf_counter() - t_ffmpeg) * 1000.0
                        if ffmpeg_result.returncode == 0 and Path(h264_path).stat().st_size > 0:
                            output_video_path = h264_path
                            logger.info("Session %s: ffmpeg H.264 re-encode successful → %s", session_id, h264_path)
                        else:
                            logger.warning(
                                "Session %s: ffmpeg re-encode failed (returncode=%d) — "
                                "keeping mp4v output. Browser may not play it natively. "
                                "stderr: %s",
                                session_id, ffmpeg_result.returncode,
                                ffmpeg_result.stderr.decode("utf-8", errors="replace")[-500:],
                            )
                    except FileNotFoundError:
                        logger.info(
                            "Session %s: ffmpeg not found — output video kept as mp4v. "
                            "Install ffmpeg and add to PATH for browser-playable H.264 output.",
                            session_id,
                        )
                    except Exception as _ff_exc:
                        logger.warning("Session %s: ffmpeg re-encode error: %s", session_id, _ff_exc)



        orchestrator.finalize(final_timestamp=last_ts)

        elapsed_total = time.perf_counter() - t_pipeline_start
        avg_fps = frame_index / max(0.001, elapsed_total)
        logger.info(
            "Session %s completed: %d frames in %.2fs (Avg FPS: %.2f; timing_ms=%s)",
            session_id, frame_index, elapsed_total, avg_fps,
            {key: round(value, 1) for key, value in timing_totals.items()},
        )

        session = db.query(MonitoringSession).filter(MonitoringSession.id == session_id).first()
        if session is not None:
            session.status = "COMPLETED"
            session.frames_processed = frame_index
            session.ended_at = dt.datetime.utcnow()
            if output_video_path is not None and Path(output_video_path).exists() and Path(output_video_path).stat().st_size > 0:
                session.output_video_path = output_video_path
            db.commit()
            try:
                from backend.services.report_export import generate_session_csv_report
                csv_path = generate_session_csv_report(db, session_id)
                if csv_path:
                    session.csv_report_path = csv_path
                    db.commit()
            except Exception as exc:
                logger.warning("CSV report generation failed for session %s: %s", session_id, exc)

        ws_manager.broadcast_threadsafe(loop, session_id, {
            "type": "completed", "frames_read": frame_index, "session_id": session_id,
            "analysis_profile": stored_session.analysis_profile if stored_session else "balanced_cpu",
            "timing_ms": {key: round(value, 1) for key, value in timing_totals.items()},
            "has_output_video": session.output_video_path is not None if session is not None else False,
            "avg_fps": round(avg_fps, 2),
            "processing_time_s": round(elapsed_total, 2),
        })
    except Exception as exc:
        logger.exception("Background video processing failed for session %s", session_id)
        try:
            session = db.query(MonitoringSession).filter(MonitoringSession.id == session_id).first()
            if session is not None:
                session.status = "FAILED"
                session.ended_at = dt.datetime.utcnow()
                db.commit()
        except Exception as db_exc:
            logger.error("Failed to mark session %s as FAILED: %s", session_id, db_exc)
        ws_manager.broadcast_threadsafe(loop, session_id, {"type": "error", "detail": str(exc)})
    finally:
        db.close()



@router.post("/{session_id}/process-pose-primary")
def process_video_pose_primary(
    session_id: str,
    with_cba: bool = False,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Starts Pose-primary processing in the background and returns
    immediately with status=PROCESSING_STARTED. Live updates stream over
    ws://.../ws/sessions/{session_id} -- connect there BEFORE calling this
    if you want to see the earliest frame updates. All synchronous
    validation (session ownership, upload presence, model availability)
    still happens here and still fails clearly (404/422/503) before
    anything is backgrounded -- unchanged from the previous synchronous
    implementation, so existing tests for those paths pass unmodified."""
    session = db.query(MonitoringSession).filter(MonitoringSession.id == session_id).first()
    if session is None or session.teacher_id != current_user.id:
        raise HTTPException(status_code=404, detail="Session not found")
    if not session.source_reference or not Path(session.source_reference).exists():
        raise HTTPException(status_code=422, detail="No uploaded video found for this session. Call /upload first.")

    profile = session.analysis_profile or settings.analysis_profile
    profile_cfg = ANALYSIS_PROFILE_PRESETS.get(profile, ANALYSIS_PROFILE_PRESETS["balanced_cpu"])
    try:
        tracker, classifier, object_detector = build_pose_primary_components(
            with_cba=with_cba, with_od=True, profile=profile
        )
    except ModelNotAvailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    # Phones are small. Give the object detector the original frame and a larger working size than the pose model
    # (previously the frame was first shrunk to 416-768 px, which made most phones undetectable in uploaded videos).
    if object_detector is not None:
        object_detector.full_resolution = True
        object_detector.imgsz = {"fast_cpu": 640, "balanced_cpu": 832, "high_accuracy": 960}.get(profile, 832)
        object_detector.confidence_threshold = min(object_detector.confidence_threshold, 0.2)
        object_detector.phone_confidence_threshold = min(object_detector.phone_confidence_threshold, 0.18)

    try:
        import cv2
        from PIL import Image  # noqa: F401
    except ImportError as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Video processing dependency missing: {exc}. Run: pip install -r requirements.txt",
        ) from exc

    # Synchronous video-file validation, restored here (it used to happen
    # inline before this endpoint was backgrounded — moving it into the
    # background thread meant a bad/undecodable video always got a 200
    # "PROCESSING_STARTED" response with the failure only surfacing later
    # as a WebSocket error message, which is not a safe/clear HTTP
    # contract). Open-and-release here so we fail fast; the background
    # thread re-opens the file fresh for the actual frame loop.
    probe = cv2.VideoCapture(session.source_reference)
    is_opened = probe.isOpened()
    fps = probe.get(cv2.CAP_PROP_FPS) if is_opened else 0
    probe.release()
    if not is_opened:
        raise HTTPException(status_code=422, detail="Could not open video file — corrupted or unsupported codec")
    if not fps or fps <= 0:
        raise HTTPException(status_code=422, detail="Video reports no/zero FPS — cannot compute video-time timestamps")

    mode = SessionMode(session.mode)
    loop = get_main_loop()
    thread = threading.Thread(
        target=_run_processing_in_background,
        args=(session_id, session.source_reference, mode, tracker, classifier, object_detector, loop),
        daemon=True,
    )
    thread.start()

    return {
        "session_id": session_id,
        "engine": "pose_primary",
        "with_cba": with_cba,
        "status": "PROCESSING_STARTED",
        "websocket_url": f"/ws/sessions/{session_id}",
    }
