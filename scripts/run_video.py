#!/usr/bin/env python3
"""
EduGuard AI — unified production video pipeline.

    VIDEO
      -> PERSON DETECTION / YOLO11-POSE (primary, validated path)
      -> TRACKING (ByteTrack)
      -> POSE KEYPOINTS
      -> POSE-PRIMARY BEHAVIOR (Focused / Writing / Looking_Away)
      -> CBA SUPPLEMENTARY BEHAVIOR (full 7-class taxonomy, never overrides Pose)
      -> OBJECT DETECTION (EduGuard-OD-v1, full frame, association to tracks)
      -> TEMPORAL BUFFER (video-time based)
      -> RISK SCORER (mode-aware; EXAM_MODE only affects scoring, never labels)
      -> EVENT ENGINE (dedup/cooldown, unchanged from the rest of the system)
      -> DATABASE (same tables/routes the API and dashboard use)
      -> RAG / EXPLANATION (Gemini -> Groq -> Llama, deterministic fallback)
      -> ANNOTATED VIDEO (bbox, track ID, Pose behavior, CBA behavior, objects, risk)

This replaces run_video.py's PREVIOUS internals (which used the CBA-primary
InferencePipeline/SessionOrchestrator). That path still exists and is still
tested (backend/inference/pipeline.py, backend/services/orchestrator.py,
POST /videos/{id}/process) — nothing there was deleted or altered. This
script now uses the Pose-primary path (backend/behavior/pose_primary.py,
backend/services/pose_primary_orchestrator.py), which is the one validated
against real classroom video, per architecture direction: "There must NOT
be two disconnected systems." This IS the single command.

Never bypasses or mocks the real models (spec §9/§80) — fails clearly with
a non-zero exit code if any required weight/dependency is missing.

Usage (Windows PowerShell):
    python scripts\run_video.py --video "path\to\video.mp4" --mode EXAM_MODE --annotate
    python scripts\run_video.py --video "path\to\video.mp4"                     # CLASSROOM_MODE, no annotated video
    python scripts\run_video.py --video "path\to\video.mp4" --max-frames 300     # quick local test
    python scripts\run_video.py --video "path\to\video.mp4" --person-confidence 0.15  # override the default

This writes its results into the SAME database the FastAPI app/dashboard
read (backend/config/settings.py DATABASE_URL) — the session/tracks/events
created here are visible through GET /sessions, GET /events/session/{id},
etc. under a fixed local CLI user (see _get_or_create_cli_user below).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.api.rag_routes import generate_rag_explanation  # noqa: E402
from backend.auth.security import hash_password  # noqa: E402
from backend.config.settings import settings  # noqa: E402
from backend.database.models import MonitoringSession, RiskEvent, User  # noqa: E402
from backend.database.session import SessionLocal, init_db  # noqa: E402
from backend.inference.schemas import SessionMode  # noqa: E402
from backend.services.frame_annotation import annotate_frame, DisplayLabelSmoother  # noqa: E402
from backend.services.model_loader import ModelNotAvailableError, build_pose_primary_components  # noqa: E402
from backend.services.pose_primary_orchestrator import PosePrimarySessionOrchestrator  # noqa: E402

CLI_USER_EMAIL = "cli-runner@eduguard.local"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run the unified EduGuard AI production pipeline against a real video.")
    p.add_argument("--video", required=True)
    p.add_argument("--mode", default="CLASSROOM_MODE", choices=["CLASSROOM_MODE", "EXAM_MODE"])
    p.add_argument("--output-dir", default="./output")
    p.add_argument("--max-frames", type=int, default=None)
    p.add_argument("--stride", type=int, default=None, help="Process every Nth frame (default: settings.inference_stride)")
    p.add_argument("--annotate", action="store_true", help="Write an annotated production video")
    p.add_argument("--person-confidence", type=float, default=None,
                    help="Override the Pose detection confidence threshold "
                         f"(default: settings.pose_primary_person_confidence = {settings.pose_primary_person_confidence})")
    p.add_argument("--progress-every", type=int, default=25)
    return p.parse_args()


def _get_or_create_cli_user(db) -> User:
    user = db.query(User).filter(User.email == CLI_USER_EMAIL).first()
    if user is None:
        user = User(email=CLI_USER_EMAIL, hashed_password=hash_password("cli-runner-not-a-real-login"), full_name="CLI Runner")
        db.add(user)
        db.commit()
        db.refresh(user)
    return user


def main() -> int:
    args = parse_args()
    video_path = Path(args.video)
    if not video_path.exists():
        print(f"[ERROR] Video not found: {video_path}")
        return 1

    print("=" * 78)
    print("EduGuard AI — Unified Production Pipeline")
    print("=" * 78)
    print(f"Video          : {video_path}")
    print(f"Mode           : {args.mode}")
    print("NOTE: --mode affects RISK SCORING ONLY (backend/behavior/temporal_risk.py's")
    print("      EXAM_MODE-only object/CBA-evidence bonuses + 1.15x multiplier). It")
    print("      never changes which Pose-primary or CBA label gets reported — confirmed")
    print("      both by code trace and by your own CLASSROOM_MODE/EXAM_MODE identical-")
    print("      output real-video test.")
    print(f"Pose weights   : {settings.eduguard_pose_model}")
    print(f"CBA weights    : {settings.eduguard_cba_model} (supplementary)")
    print(f"OD weights     : {settings.eduguard_od_model} (object evidence)")

    person_confidence = args.person_confidence if args.person_confidence is not None else settings.pose_primary_person_confidence
    print(f"Person detection confidence threshold: {person_confidence}")

    print("\nLoading real models (Pose primary, CBA + OD supplementary/object evidence)...")
    try:
        tracker, classifier, object_detector = build_pose_primary_components(
            with_cba=True, with_od=True, person_confidence=person_confidence,
        )
    except ModelNotAvailableError as exc:
        print(f"\n[FATAL] {exc}")
        print("Refusing to continue with a mock/fake model.")
        return 1
    print("[OK] YOLO11-Pose, EduGuard-CBA-v1, EduGuard-OD-v1 all loaded.\n")

    try:
        import cv2
        from PIL import Image
    except ImportError as exc:
        print(f"\n[FATAL] Missing dependency: {exc}. Run: pip install -r requirements.txt")
        return 1

    def crop_fn(frame, bbox):
        h, w = frame.shape[:2]
        x1, y1 = max(0, int(bbox.x1)), max(0, int(bbox.y1))
        x2, y2 = min(w, int(bbox.x2)), min(h, int(bbox.y2))
        if x2 <= x1 or y2 <= y1:
            return None
        crop_bgr = frame[y1:y2, x1:x2]
        return Image.fromarray(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB))

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"\n[FATAL] Could not open video: {video_path}")
        return 1
    fps = cap.get(cv2.CAP_PROP_FPS) or 0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    reported_frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if fps <= 0:
        print("\n[FATAL] Video reports invalid FPS — cannot compute video-time timestamps.")
        return 1
    print(f"Video FPS: {fps:.2f} | Resolution: {width}x{height} | Reported frames: {reported_frame_count}\n")

    # --- Database: same tables/rows the API and dashboard read ---
    init_db()
    db = SessionLocal()
    user = _get_or_create_cli_user(db)
    mode = SessionMode(args.mode)
    monitoring_session = MonitoringSession(
        teacher_id=user.id, mode=mode.value, source_type="UPLOADED_VIDEO", source_reference=str(video_path),
        status="RUNNING",
    )
    db.add(monitoring_session)
    db.commit()
    db.refresh(monitoring_session)
    session_id = monitoring_session.id
    print(f"Database session_id: {session_id}")
    print(f"  Inspect after `uvicorn backend.main:app --reload`: GET /sessions/{session_id}, GET /events/session/{session_id}\n")

    from backend.services.frame_annotation import annotate_canonical_frame

    orchestrator = PosePrimarySessionOrchestrator(
        db=db, session_id=session_id, tracker=tracker, mode=mode,
        classifier=classifier, object_detector=object_detector, crop_fn=crop_fn,
        rag_generate_fn=generate_rag_explanation,
        pose_interval=settings.pose_interval,
        object_detection_interval=settings.object_detection_interval,
        inference_max_dimension=settings.inference_max_dimension,
        enable_half_precision=settings.enable_half_precision,
        db_batch_size=settings.db_batch_size,
    )
    # Same shared annotation implementation the dashboard's upload-video
    # output-video writer and live-camera preview use — see
    # backend/services/frame_annotation.py's module docstring. One
    # smoother instance for this whole run.
    display_smoother = DisplayLabelSmoother(min_hold_seconds=settings.display_label_min_hold_seconds, mode=mode)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    writer = None
    annotated_path = None
    if args.annotate:
        annotated_path = output_dir / f"production_{video_path.stem}_{int(time.time())}.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(annotated_path), fourcc, fps, (width, height))
        print(f"Annotated video will be written to: {annotated_path}\n")

    stride = max(1, args.stride if args.stride is not None else settings.inference_stride)
    frame_index = 0
    processed_count = 0
    start_time = time.monotonic()
    last_video_ts = 0.0

    print("Processing...\n")
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if args.max_frames is not None and frame_index >= args.max_frames:
                break

            video_ts = frame_index / fps
            last_video_ts = video_ts

            orchestrator.process_frame(
                frame=frame, frame_index=frame_index, video_timestamp=video_ts, device=settings.inference_device,
            )
            processed_count += 1

            if writer is not None:
                canonical_state = orchestrator.last_canonical_frame
                annotated_frame = annotate_canonical_frame(
                    cv2, frame, canonical_state, smoother=display_smoother
                )
                writer.write(annotated_frame)

            if processed_count % args.progress_every == 0:
                elapsed = time.monotonic() - start_time
                proc_fps = processed_count / elapsed if elapsed > 0 else 0.0
                print(f"  frame {frame_index} (t={video_ts:.1f}s) | processed={processed_count} "
                      f"| processing_fps={proc_fps:.2f}")

            frame_index += 1
    finally:
        cap.release()
        if writer is not None:
            writer.release()

    orchestrator.finalize(final_timestamp=last_video_ts)
    monitoring_session.status = "COMPLETED"
    db.commit()

    events = db.query(RiskEvent).filter(RiskEvent.session_id == session_id).all()

    elapsed = time.monotonic() - start_time
    processing_fps = processed_count / elapsed if elapsed > 0 else 0.0

    print("\n" + "=" * 78)
    print("SUMMARY")
    print("=" * 78)
    print(f"Frames read: {frame_index}  |  Frames processed: {processed_count}")
    print(f"Processing time: {elapsed:.1f}s  |  Processing FPS: {processing_fps:.2f}")
    print(f"Risk events persisted: {len(events)}")
    for ev in events:
        print(f"  [{ev.risk_level}] track={ev.track_id} score={ev.peak_score:.2f} "
              f"{ev.start_video_ts:.1f}s-{ev.end_video_ts:.1f}s reasons={ev.reasons}")
        if ev.rag_explanation:
            print(f"      explanation: {ev.rag_explanation}")

    print(f"\nDatabase session_id: {session_id}")
    print("Inspect via the API (after `uvicorn backend.main:app --reload`):")
    print(f"  GET /sessions/{session_id}")
    print(f"  GET /events/session/{session_id}")
    if annotated_path is not None:
        print(f"\nAnnotated video: {annotated_path}")

    db.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
