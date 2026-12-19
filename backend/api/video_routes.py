from __future__ import annotations

import shutil
import uuid
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, UploadFile
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from backend.auth.dependencies import get_current_user
from backend.config.settings import settings
from backend.database.models import MonitoringSession, User
from backend.database.session import get_db
from backend.inference.schemas import SessionMode
from backend.services.model_loader import ModelNotAvailableError, build_inference_pipeline
from backend.services.orchestrator import SessionOrchestrator

router = APIRouter(prefix="/videos", tags=["videos"])

ALLOWED_EXTENSIONS = set(settings.allowed_video_extensions.split(","))


@router.get("/{session_id}/file")
def get_video_file(
    session_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Serves the ORIGINAL uploaded video for real playback in the
    frontend's "Input Video" panel — this is the same file the pipeline
    processed, not a re-encoded or reduced copy. Requires authentication
    (the frontend fetches this with its Authorization header and creates a
    blob URL, since a plain <video src> can't send custom headers)."""
    session = db.query(MonitoringSession).filter(MonitoringSession.id == session_id).first()
    if session is None or session.teacher_id != current_user.id:
        raise HTTPException(status_code=404, detail="Session not found")
    if not session.source_reference or not Path(session.source_reference).exists():
        raise HTTPException(status_code=404, detail="No uploaded video file for this session")
    return FileResponse(session.source_reference, media_type="video/mp4")


@router.get("/{session_id}/output-file")
def get_output_video_file(
    session_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Serves the COMPLETE annotated output video generated once processing
    finishes (backend/api/pose_primary_video_routes.py's background loop —
    written frame-for-frame alongside the input so it shares the exact
    same duration/FPS/timeline, letting the frontend play both as normal,
    synchronized HTML5 <video> elements). 404s honestly if generation
    failed (e.g. no working codec on this machine) or hasn't run yet."""
    session = db.query(MonitoringSession).filter(MonitoringSession.id == session_id).first()
    if session is None or session.teacher_id != current_user.id:
        raise HTTPException(status_code=404, detail="Session not found")
    if not session.output_video_path or not Path(session.output_video_path).exists():
        raise HTTPException(status_code=404, detail="No output video was generated for this session")
    media_type = "video/webm" if str(session.output_video_path).endswith(".webm") else "video/mp4"
    return FileResponse(session.output_video_path, media_type=media_type)


@router.get("/{session_id}/report.csv")
def get_session_csv_report(
    session_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Serves the real, backend-generated CSV report
    (backend/services/report_export.py) — one row per canonical stable
    student, never raw tracker ids. 404s honestly if it hasn't been
    generated (e.g. the session hasn't completed, or generation failed)."""
    session = db.query(MonitoringSession).filter(MonitoringSession.id == session_id).first()
    if session is None or session.teacher_id != current_user.id:
        raise HTTPException(status_code=404, detail="Session not found")
    if not session.csv_report_path or not Path(session.csv_report_path).exists():
        raise HTTPException(status_code=404, detail="No CSV report has been generated for this session")
    return FileResponse(
        session.csv_report_path, media_type="text/csv",
        filename=f"eduguard-report-{session_id}.csv",
    )


@router.post("/{session_id}/upload")
def upload_video(
    session_id: str,
    file: UploadFile,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    session = db.query(MonitoringSession).filter(MonitoringSession.id == session_id).first()
    if session is None or session.teacher_id != current_user.id:
        raise HTTPException(status_code=404, detail="Session not found")

    ext = Path(file.filename or "").suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=422, detail=f"Unsupported extension {ext}. Allowed: {sorted(ALLOWED_EXTENSIONS)}")

    upload_dir = Path(settings.upload_dir)
    upload_dir.mkdir(parents=True, exist_ok=True)
    safe_name = f"{session_id}_{uuid.uuid4().hex[:8]}{ext}"  # never trust the client filename directly, spec §63
    dest = upload_dir / safe_name

    with dest.open("wb") as out:
        shutil.copyfileobj(file.file, out)

    session.source_reference = str(dest)
    db.commit()

    return {"session_id": session_id, "stored_as": str(dest), "status": "UPLOADED"}


@router.post("/{session_id}/process")
def process_video(
    session_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Compatibility route using the same pose-primary policy and snapshots."""
    from backend.api.pose_primary_video_routes import process_video_pose_primary
    return process_video_pose_primary(session_id=session_id, with_cba=False,
                                      db=db, current_user=current_user)
