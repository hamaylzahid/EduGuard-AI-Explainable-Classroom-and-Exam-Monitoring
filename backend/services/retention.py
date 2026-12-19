"""
Data-retention job.

The settings VIDEO_RETENTION_DAYS and BIOMETRIC_RETENTION_DAYS are privacy promises, so they are enforced here:

* video files (uploads, annotated output, evidence snapshots, attendance uploads) older than
  ``video_retention_days`` are deleted from disk;
* face embeddings (and their reference-photo thumbnails) older than ``biometric_retention_days`` are deleted.

Session, event and attendance ROWS are kept (reports and history stay readable); only the personal media is
removed. Only files inside the project folder are ever touched, and symbolic links are never followed.
The job runs at start-up and then once a day, and developers can preview or run it from the console.
"""
from __future__ import annotations

import datetime as dt
import json
import logging
import time
from pathlib import Path

from sqlalchemy.orm import Session

from backend.config.settings import BASE_DIR, settings
from backend.database.attendance_models import StudentFaceEmbedding
from backend.database.models import AuditLog

logger = logging.getLogger("eduguard.retention")

ATTENDANCE_UPLOADS = Path("data/attendance_uploads")
ATTENDANCE_PHOTOS = Path("data/attendance_photos")


def _inside_project(path: Path) -> bool:
    try:
        resolved = path.resolve()
        base = BASE_DIR.resolve()
        return resolved != base and base in resolved.parents
    except OSError:
        return False


def _expired_files(root: Path, cutoff: float):
    if not root.exists() or not root.is_dir():
        return
    for item in root.rglob("*"):
        try:
            if item.is_symlink() or not item.is_file():
                continue
            if item.stat().st_mtime < cutoff:
                yield item
        except OSError:
            continue


def _purge(roots: list[Path], days: int, dry_run: bool) -> dict:
    cutoff = time.time() - days * 86400
    count = size = 0
    skipped: list[str] = []
    for root in roots:
        if not _inside_project(root):
            if root.exists():
                skipped.append(str(root))
            continue
        for file in _expired_files(root, cutoff):
            try:
                size += file.stat().st_size
                if not dry_run:
                    file.unlink(missing_ok=True)
                count += 1
            except OSError as exc:
                logger.warning("Could not delete %s: %s", file, exc)
    return {"files": count, "megabytes": round(size / 1048576, 2), "skipped_outside_project": skipped}


def run_retention(db: Session, dry_run: bool = False, actor_id: str | None = None) -> dict:
    video_days = max(1, int(settings.video_retention_days))
    bio_days = max(1, int(settings.biometric_retention_days))

    video = _purge(
        [Path(settings.upload_dir), Path(settings.output_video_dir), Path(settings.evidence_dir), ATTENDANCE_UPLOADS],
        video_days, dry_run)

    # Face data: embeddings older than the window, plus reference photos older than the window.
    cutoff = dt.datetime.utcnow() - dt.timedelta(days=bio_days)
    expired = db.query(StudentFaceEmbedding).filter(StudentFaceEmbedding.created_at < cutoff).all()
    embeddings = len(expired)
    if not dry_run:
        for row in expired:
            if row.source_image_path:
                path = Path(row.source_image_path)
                if path.is_file() and not path.is_symlink() and _inside_project(path):
                    path.unlink(missing_ok=True)
            db.delete(row)
    photos = _purge([ATTENDANCE_PHOTOS], bio_days, dry_run)
    biometric = {"embeddings": embeddings, "photos": photos["files"], "skipped_outside_project": photos["skipped_outside_project"]}

    result = {"dry_run": dry_run, "video_retention_days": video_days, "biometric_retention_days": bio_days, "video": video, "biometric": biometric}
    if not dry_run:
        if video["files"] or embeddings or photos["files"]:
            db.add(AuditLog(actor_id=actor_id, action="RETENTION_PURGE", details_json=json.dumps(
                {"video_files": video["files"], "video_mb": video["megabytes"], "embeddings": embeddings, "photos": photos["files"]})))
        db.commit()
        logger.info("Retention run: %s", result)
    return result
