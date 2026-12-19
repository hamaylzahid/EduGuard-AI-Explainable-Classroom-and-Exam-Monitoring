from __future__ import annotations
import datetime as dt
import json
import imghdr
import tempfile
import uuid
import shutil
from pathlib import Path
from fastapi import APIRouter, Depends, HTTPException, UploadFile, File
from fastapi.responses import FileResponse, StreamingResponse
import csv, io
import logging, time
logger = logging.getLogger("eduguard.attendance")
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session
from sqlalchemy.exc import IntegrityError
from backend.auth.dependencies import get_current_user
from backend.config.settings import settings
from backend.database.session import get_db
from backend.database.models import AuditLog, User
from backend.database.attendance_models import AttendanceRecord, AttendanceSession, AttendanceStudent, StudentFaceEmbedding
from backend.attendance.live_manager import live_attendance
from backend.attendance.live_manager import video_attendance, VideoAttendanceState

MAX_IMAGE_BYTES = 8 * 1024 * 1024

# Reference-photo thumbnails live on the server (not in one browser) and are biometric data, so they are removed
# together with the face data and by the retention job. Layout: data/attendance_photos/<owner_id>/<student_id>.jpg
PHOTO_ROOT = Path("data/attendance_photos")

def _photo_path(owner_id: str, student_id: str) -> Path:
    return PHOTO_ROOT / owner_id / f"{student_id}.jpg"

def _save_thumbnail(owner_id: str, student_id: str, image, replace: bool = False) -> None:
    path = _photo_path(owner_id, student_id)
    if path.exists() and not replace:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    thumb = image.copy(); thumb.thumbnail((360, 360))
    thumb.save(path, "JPEG", quality=82)

def _delete_thumbnail(owner_id: str, student_id: str) -> bool:
    path = _photo_path(owner_id, student_id)
    if path.exists():
        path.unlink(missing_ok=True); return True
    return False

# Results of /identify-image are remembered on the SERVER for a few minutes. Confirming attendance can then only
# use students and confidence values that the server itself produced, never numbers sent by the browser.
_IDENTIFICATION_TTL_SECONDS = 15 * 60
_identifications: dict[str, dict] = {}

def _remember_identification(owner_id: str, results: list[dict]) -> str:
    now = time.time()
    for key in [k for k, v in _identifications.items() if now - v["at"] > _IDENTIFICATION_TTL_SECONDS]:
        _identifications.pop(key, None)
    token = uuid.uuid4().hex
    _identifications[token] = {"owner": owner_id, "at": now, "students": {
        r["student_id"]: float(r.get("match_confidence", 0.0)) for r in results if r.get("status") == "KNOWN_STUDENT" and r.get("student_id")}}
    return token
ALLOWED_IMAGE_TYPES = {"image/jpeg", "image/png", "image/webp"}
ALLOWED_VIDEO_TYPES = {"video/mp4", "video/webm", "video/quicktime", "video/x-msvideo"}
MAX_VIDEO_BYTES = 512 * 1024 * 1024

def _read_image(upload: UploadFile):
    if upload.content_type not in ALLOWED_IMAGE_TYPES:
        raise HTTPException(415, "Only JPEG, PNG, and WEBP enrollment images are supported")
    data = upload.file.read(MAX_IMAGE_BYTES + 1)
    if len(data) > MAX_IMAGE_BYTES:
        raise HTTPException(413, "Image exceeds the 8 MB limit")
    if not data or imghdr.what(None, data) not in {"jpeg", "png", "webp"}:
        raise HTTPException(400, "Uploaded file is not a valid image")
    try:
        from PIL import Image
        import io
        image = Image.open(io.BytesIO(data)); image.verify()
        image = Image.open(io.BytesIO(data)).convert("RGB")
        return data, image
    except Exception as exc:
        raise HTTPException(400, "Image is corrupted or unreadable") from exc

def _save_video(upload, owner_id):
    if upload.content_type not in ALLOWED_VIDEO_TYPES: raise HTTPException(415, "Unsupported video format")
    root = Path("data/attendance_uploads") / owner_id; root.mkdir(parents=True, exist_ok=True)
    # Keep a real video extension: some OpenCV backends choose the decoder from the file name.
    suffix = Path(upload.filename or "").suffix.lower()
    if suffix not in {".mp4", ".webm", ".mov", ".avi", ".mkv", ".m4v"}:
        suffix = {"video/mp4": ".mp4", "video/webm": ".webm", "video/quicktime": ".mov", "video/x-msvideo": ".avi"}.get(upload.content_type, ".mp4")
    target = root / f"{uuid.uuid4().hex}{suffix}"
    size = 0
    with target.open("wb") as out:
        while chunk := upload.file.read(1024 * 1024):
            size += len(chunk)
            if size > MAX_VIDEO_BYTES: target.unlink(missing_ok=True); raise HTTPException(413, "Video exceeds the 512 MB limit")
            out.write(chunk)
    return str(target)

router = APIRouter(prefix="/attendance", tags=["attendance"])

class StudentCreate(BaseModel):
    student_code: str = Field(min_length=1, max_length=80)
    full_name: str = Field(min_length=1, max_length=200)
    class_section: str | None = None

class IdentificationConfirm(BaseModel):
    student_id: str
    confidence: float = 0.0
    source: str = "IMAGE_ATTENDANCE_CHECK"

class LiveStart(BaseModel):
    session_name: str = "Live Attendance"

def _audit(db, user, action, details):
    db.add(AuditLog(actor_id=user.id, action=action, details_json=json.dumps(details)))

@router.get("/status")
def attendance_status():
    """Reports 'available' only when the face models can really be loaded, not just when packages exist."""
    from backend.attendance.face_engine import get_attendance_engine
    engine = get_attendance_engine()
    status = engine.status
    if status.available:
        try:
            engine.warmup()  # no-op once loaded
        except Exception as exc:  # noqa: BLE001
            return {"available": False, "detector": status.detector, "embedder": status.embedder, "reason": f"models could not be loaded: {exc}"}
    return {"available": status.available, "detector": status.detector, "embedder": status.embedder, "reason": status.reason}

def _student_dict(student, photo_count):
    return {"id": student.id, "student_code": student.student_code, "full_name": student.full_name, "class_section": student.class_section,
            "is_active": student.is_active, "enrollment_date": student.enrollment_date, "created_at": student.created_at,
            "reference_photo_count": photo_count, "has_embedding": photo_count > 0,
            "has_photo": _photo_path(student.owner_id, student.id).exists()}

@router.get("/students")
def list_students(db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    from sqlalchemy import func
    students = db.query(AttendanceStudent).filter(AttendanceStudent.owner_id == user.id).order_by(AttendanceStudent.full_name).all()
    counts = dict(db.query(StudentFaceEmbedding.student_id, func.count(StudentFaceEmbedding.id)).join(AttendanceStudent, AttendanceStudent.id == StudentFaceEmbedding.student_id).filter(AttendanceStudent.owner_id == user.id).group_by(StudentFaceEmbedding.student_id).all())
    return [_student_dict(s, counts.get(s.id, 0)) for s in students]

@router.get("/students/{student_id}")
def student_detail(student_id: str, db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    """One registered student: profile, number of reference photos and recent attendance history."""
    student = db.query(AttendanceStudent).filter(AttendanceStudent.id == student_id, AttendanceStudent.owner_id == user.id).first()
    if not student: raise HTTPException(404, "Student not found")
    photos = db.query(StudentFaceEmbedding).filter(StudentFaceEmbedding.student_id == student.id).count()
    rows = (db.query(AttendanceRecord, AttendanceSession).join(AttendanceSession, AttendanceSession.id == AttendanceRecord.attendance_session_id)
            .filter(AttendanceRecord.student_id == student.id, AttendanceSession.owner_id == user.id).order_by(AttendanceSession.created_at.desc()).limit(20).all())
    present = {"PRESENT", "MANUALLY_CONFIRMED"}
    history = [{"record_id": r.id, "session_id": s.id, "session_name": s.session_name, "source_type": s.source_type, "date": s.started_at or s.created_at,
                "status": r.status, "observation_count": r.observation_count or 0, "average_confidence": r.average_confidence} for r, s in rows]
    total_sessions = db.query(AttendanceSession).filter(AttendanceSession.owner_id == user.id, AttendanceSession.status == "COMPLETED").count()
    return {**_student_dict(student, photos), "updated_at": student.updated_at,
            "stats": {"times_present": sum(1 for h in history if h["status"] in present), "recent_records": len(history), "completed_sessions": total_sessions},
            "history": history}

@router.post("/students", status_code=201)
def create_student(payload: StudentCreate, db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    existing = db.query(AttendanceStudent).filter(AttendanceStudent.owner_id == user.id, AttendanceStudent.student_code == payload.student_code).first()
    if existing:
        raise HTTPException(409, "A student with this ID already exists in your roster")
    student = AttendanceStudent(owner_id=user.id, **payload.model_dump())
    try:
        db.add(student); db.flush(); _audit(db, user, "ATTENDANCE_STUDENT_ENROLLED", {"student_id": student.id}); db.commit(); db.refresh(student)
    except IntegrityError as exc:
        db.rollback()
        raise HTTPException(409, "A student with this ID already exists in your roster") from exc
    return student

@router.delete("/students/{student_id}")
def delete_student(student_id: str, db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    student = db.query(AttendanceStudent).filter(AttendanceStudent.id == student_id, AttendanceStudent.owner_id == user.id).first()
    if not student: raise HTTPException(404, "Student not found")
    # Attendance rows reference the student, so they go first; embeddings cascade with the student.
    removed_records = db.query(AttendanceRecord).filter(AttendanceRecord.student_id == student.id).delete(synchronize_session=False)
    photo_removed = _delete_thumbnail(user.id, student.id)
    db.delete(student); _audit(db, user, "ATTENDANCE_STUDENT_DELETED", {"student_id": student_id, "records_removed": removed_records}); db.commit()
    return {"deleted": True, "records_removed": removed_records, "photo_removed": photo_removed}


@router.delete("/students/{student_id}/biometric-data")
def delete_biometric_data(student_id: str, db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    """Delete enrolled face embeddings and their private source files while preserving attendance history."""
    student = db.query(AttendanceStudent).filter(
        AttendanceStudent.id == student_id, AttendanceStudent.owner_id == user.id
    ).first()
    if not student:
        raise HTTPException(404, "Student not found")
    embeddings = db.query(StudentFaceEmbedding).filter(StudentFaceEmbedding.student_id == student.id).all()
    removed_files = 0
    for embedding in embeddings:
        if embedding.source_image_path:
            path = Path(embedding.source_image_path)
            if path.exists() and path.is_file():
                path.unlink(missing_ok=True); removed_files += 1
        db.delete(embedding)
    photo_removed = _delete_thumbnail(user.id, student.id)
    _audit(db, user, "ATTENDANCE_BIOMETRIC_DATA_DELETED", {"student_id": student.id, "embedding_count": len(embeddings)})
    db.commit()
    return {"deleted": True, "embedding_count": len(embeddings), "source_files_removed": removed_files + (1 if photo_removed else 0)}

@router.post("/students/{student_id}/photos", status_code=201)
def enroll_photo(student_id: str, file: UploadFile = File(...), db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    if not settings.allow_biometric_enrollment:
        raise HTTPException(403, "Biometric enrollment is disabled by workspace privacy settings")
    student = db.query(AttendanceStudent).filter(AttendanceStudent.id == student_id, AttendanceStudent.owner_id == user.id, AttendanceStudent.is_active.is_(True)).first()
    if not student: raise HTTPException(404, "Active student not found")
    _, image = _read_image(file)
    from backend.attendance.face_engine import get_attendance_engine, AttendanceModelUnavailable
    try:
        vector, quality = get_attendance_engine().embed_one(__import__('numpy').array(image))
    except AttendanceModelUnavailable as exc:
        raise HTTPException(503, f"Attendance recognition model unavailable: {exc}")
    except ValueError as exc:
        raise HTTPException(422, str(exc))
    from backend.database.attendance_models import StudentFaceEmbedding
    row = StudentFaceEmbedding(student_id=student.id, embedding_vector=json.dumps(vector), model_name="ArcFace", model_version="configured")
    # Keep original uploads outside the public frontend tree.
    row.source_image_path = f"attendance/{user.id}/{student.id}/{file.filename or 'reference'}.bin"
    db.add(row); _audit(db, user, "ATTENDANCE_ENROLLMENT_PHOTO_ADDED", {"student_id": student.id, "quality": quality}); db.commit()
    try:
        _save_thumbnail(user.id, student.id, image)  # first photo becomes the profile picture
    except Exception:  # noqa: BLE001 - a thumbnail problem must never undo a successful enrollment
        logger.warning("Could not save reference thumbnail for student %s", student.id)
    return {"id": row.id, "student_id": student.id, "quality": quality, "embedding_saved": True}

@router.get("/students/{student_id}/photo")
def student_photo(student_id: str, db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    student = db.query(AttendanceStudent).filter(AttendanceStudent.id == student_id, AttendanceStudent.owner_id == user.id).first()
    path = _photo_path(user.id, student_id) if student else None
    if not path or not path.exists(): raise HTTPException(404, "No reference photo stored for this student")
    return FileResponse(path, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=300"})

@router.post("/identify-image")
def identify_image(file: UploadFile = File(...), db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    request_started = time.perf_counter()
    _, image = _read_image(file)
    from backend.attendance.face_engine import get_attendance_engine, AttendanceModelUnavailable
    from backend.database.attendance_models import StudentFaceEmbedding
    rows = db.query(AttendanceStudent, StudentFaceEmbedding).join(StudentFaceEmbedding).filter(AttendanceStudent.owner_id == user.id, AttendanceStudent.is_active.is_(True)).all()
    enrolled = [(student, json.loads(embedding.embedding_vector)) for student, embedding in rows]
    try:
        result = get_attendance_engine().identify_many(__import__('numpy').array(image), enrolled)
    except AttendanceModelUnavailable as exc:
        raise HTTPException(503, f"Attendance recognition model unavailable: {exc}")
    except ValueError as exc:
        raise HTTPException(422, str(exc))
    payload = {"results": result, "identification_id": _remember_identification(user.id, result), "attendance_saved": False, "timing_ms": {**get_attendance_engine().last_timing, "image_decode_ms": 0.0, "image_total_ms": round((time.perf_counter() - request_started) * 1000.0, 2)}}
    logger.info("attendance_image_timing owner=%s timing_ms=%s", user.id, payload["timing_ms"])
    return payload

def _valid_identification(token: str, owner_id: str):
    entry = _identifications.get(token)
    if not entry or entry["owner"] != owner_id or time.time() - entry["at"] > _IDENTIFICATION_TTL_SECONDS:
        _identifications.pop(token, None)
        return None
    return entry

class IdentificationBatchConfirm(BaseModel):
    identification_id: str
    student_ids: list[str] = Field(min_length=1, max_length=200)

@router.post("/identify-image/confirm-batch", status_code=201)
def confirm_identification_batch(payload: IdentificationBatchConfirm, db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    """Marks the chosen students present from ONE analysed image, in ONE attendance session.
    Only students (and confidence values) that the server itself recognised in that image are accepted."""
    entry = _valid_identification(payload.identification_id, user.id)
    if entry is None:
        raise HTTPException(409, "This analysis has expired. Analyse the image again before marking attendance.")
    ids = list(dict.fromkeys(payload.student_ids))
    not_recognised = [i for i in ids if i not in entry["students"]]
    if not_recognised:
        raise HTTPException(422, "Some students were not recognised in the analysed image, or were already confirmed.")
    students = db.query(AttendanceStudent).filter(AttendanceStudent.id.in_(ids), AttendanceStudent.owner_id == user.id, AttendanceStudent.is_active.is_(True)).all()
    if len(students) != len(ids):
        raise HTTPException(404, "Active student not found")
    registered = db.query(AttendanceStudent).filter(AttendanceStudent.owner_id == user.id, AttendanceStudent.is_active.is_(True)).count()
    session = AttendanceSession(owner_id=user.id, session_name="Image Attendance Check", source_type="IMAGE_ATTENDANCE_CHECK", status="COMPLETED",
                                completed_at=dt.datetime.utcnow(), total_registered_students=registered, total_present_students=len(students))
    db.add(session); db.flush()
    record_ids = []
    for student in students:
        conf = entry["students"].pop(student.id)
        record = AttendanceRecord(attendance_session_id=session.id, student_id=student.id, status="MANUALLY_CONFIRMED", observation_count=1,
                                  best_confidence=conf, average_confidence=conf, manually_confirmed=True)
        db.add(record); db.flush(); record_ids.append(record.id)
    _audit(db, user, "ATTENDANCE_RECORD_CONFIRMED", {"session_id": session.id, "records": record_ids, "source": "IMAGE_ATTENDANCE_CHECK"}); db.commit()
    return {"session_id": session.id, "record_ids": record_ids, "marked_present": len(students)}

@router.post("/identify-image/confirm", status_code=201)
def confirm_identification(payload: IdentificationConfirm, db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    """Single-student confirm kept for older clients. The confidence sent by the browser is ignored: the server uses
    the value from its own most recent analysis that recognised this student."""
    token = next((t for t, e in sorted(_identifications.items(), key=lambda kv: -kv[1]["at"]) if _valid_identification(t, user.id) and payload.student_id in e["students"]), None)
    if token is None:
        raise HTTPException(409, "No recent image analysis recognised this student. Analyse the image again.")
    result = confirm_identification_batch(IdentificationBatchConfirm(identification_id=token, student_ids=[payload.student_id]), db, user)
    return {"record_id": result["record_ids"][0], "session_id": result["session_id"], "status": "MANUALLY_CONFIRMED", "student_id": payload.student_id}

@router.post("/live/start")
def live_start(payload: LiveStart, db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    session = AttendanceSession(owner_id=user.id, session_name=payload.session_name, source_type="LIVE_CAMERA", status="RUNNING")
    db.add(session); db.commit(); db.refresh(session); live_attendance.start(session.id, user.id)
    return {"session_id": session.id, "status": "RUNNING"}

@router.post("/live/{session_id}/frame")
def live_frame(session_id: str, file: UploadFile = File(...), db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    state = live_attendance.get(session_id, user.id)
    session = db.query(AttendanceSession).filter(AttendanceSession.id == session_id, AttendanceSession.owner_id == user.id).first()
    if not state or not session: raise HTTPException(404, "Live attendance session not found")
    _, image = _read_image(file)
    from backend.attendance.face_engine import get_attendance_engine, AttendanceModelUnavailable
    from backend.database.attendance_models import StudentFaceEmbedding
    rows = db.query(AttendanceStudent, StudentFaceEmbedding).join(StudentFaceEmbedding).filter(AttendanceStudent.owner_id == user.id, AttendanceStudent.is_active.is_(True)).all()
    enrolled = [(student, json.loads(embedding.embedding_vector)) for student, embedding in rows]
    try: results = get_attendance_engine().identify_many(__import__('numpy').array(image), enrolled)
    except AttendanceModelUnavailable as exc: raise HTTPException(503, f"Attendance recognition model unavailable: {exc}")
    except ValueError as exc: raise HTTPException(422, str(exc))
    for result in results:
        sid = result.get("student_id")
        if result["status"] == "KNOWN_STUDENT" and sid:
            state.observations.setdefault(sid, []).append(float(result.get("match_confidence", 0)))
            if len(state.observations[sid]) >= 3 and sid not in state.present:
                state.present.add(sid)
                vals = state.observations[sid]
                db.add(AttendanceRecord(attendance_session_id=session.id, student_id=sid, status="PRESENT", observation_count=len(vals), best_confidence=max(vals), average_confidence=sum(vals)/len(vals)))
                result["marked_present"] = True
            result["marked_present"] = result.get("marked_present", sid in state.present)
    db.commit()
    return {"session_id": session.id, "results": results}

@router.post("/live/{session_id}/stop")
def live_stop(session_id: str, db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    state = live_attendance.stop(session_id, user.id)
    session = db.query(AttendanceSession).filter(AttendanceSession.id == session_id, AttendanceSession.owner_id == user.id).first()
    if not state or not session: raise HTTPException(404, "Live attendance session not found")
    session.status = "COMPLETED"; session.completed_at = dt.datetime.utcnow(); session.total_present_students = len(state.present); db.commit()
    return {"session_id": session_id, "status": session.status, "present_count": len(state.present)}

@router.post("/live/{session_id}/clear")
def live_clear(session_id: str, user: User = Depends(get_current_user)):
    if not live_attendance.clear(session_id, user.id): raise HTTPException(404, "Live attendance session not found")
    return {"session_id": session_id, "cleared": True}

@router.post("/video/upload", status_code=201)
def attendance_video_upload(file: UploadFile = File(...), db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    path = _save_video(file, user.id); session = AttendanceSession(owner_id=user.id, session_name=file.filename or "Attendance Video", source_type="UPLOADED_VIDEO", source_path=path, status="UPLOADED")
    db.add(session); db.commit(); db.refresh(session); video_attendance[session.id] = VideoAttendanceState(owner_id=user.id)
    return {"session_id": session.id, "status": session.status}

@router.post("/video/{session_id}/start")
def attendance_video_start(session_id: str, db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    session = db.query(AttendanceSession).filter_by(id=session_id, owner_id=user.id).first()
    if not session or session.status not in {"UPLOADED", "FAILED"}: raise HTTPException(404, "Attendance video not found or already started")
    state = video_attendance.setdefault(session_id, VideoAttendanceState(owner_id=user.id)); state.status = "RUNNING"; session.status = "RUNNING"; db.commit()
    from backend.attendance.video_service import start_video; start_video(session_id, user.id, session.source_path)
    return {"session_id": session_id, "status": "RUNNING"}

@router.get("/video/{session_id}/progress")
def attendance_video_progress(session_id: str, user: User = Depends(get_current_user)):
    state = video_attendance.get(session_id)
    if not state or state.owner_id != user.id: raise HTTPException(404, "Attendance video not found")
    return {"session_id": session_id, "status": state.status, "processed_frames": state.processed_frames, "total_frames": state.total_frames, "sampled_frame_count": state.sampled_frame_count, "recognition_call_count": state.recognition_call_count, "percent": round(state.processed_frames / state.total_frames * 100, 1) if state.total_frames else 0.0, "processing_fps": round(state.processing_fps, 2), "error": state.error, "timing": state.timing}

@router.post("/video/{session_id}/cancel")
def attendance_video_cancel(session_id: str, user: User = Depends(get_current_user)):
    state = video_attendance.get(session_id)
    if not state or state.owner_id != user.id: raise HTTPException(404, "Attendance video not found")
    state.cancel_requested = True; return {"session_id": session_id, "status": "CANCEL_REQUESTED"}

@router.get("/sessions")
def attendance_sessions(db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    rows = db.query(AttendanceSession).filter(AttendanceSession.owner_id == user.id).order_by(AttendanceSession.created_at.desc()).all()
    names: dict[str, list[str]] = {}
    for sid, full_name in (db.query(AttendanceRecord.attendance_session_id, AttendanceStudent.full_name)
            .join(AttendanceStudent, AttendanceStudent.id == AttendanceRecord.student_id)
            .join(AttendanceSession, AttendanceSession.id == AttendanceRecord.attendance_session_id)
            .filter(AttendanceSession.owner_id == user.id, AttendanceRecord.status.in_(["PRESENT", "MANUALLY_CONFIRMED"]))
            .order_by(AttendanceStudent.full_name).all()):
        names.setdefault(sid, []).append(full_name)
    return [{"present_students": names.get(s.id, []), "id": s.id, "session_name": s.session_name, "source_type": s.source_type, "status": s.status, "started_at": s.started_at, "completed_at": s.completed_at, "total_registered_students": s.total_registered_students or 0, "total_present_students": s.total_present_students or 0, "total_unknown_faces": s.total_unknown_faces or 0, "failure_reason": video_attendance.get(s.id).error if video_attendance.get(s.id) else None} for s in rows]

@router.get("/sessions/{session_id}")
def attendance_session_detail(session_id: str, db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    s = db.query(AttendanceSession).filter_by(id=session_id, owner_id=user.id).first()
    if not s: raise HTTPException(404, "Attendance session not found")
    records = db.query(AttendanceRecord, AttendanceStudent).join(AttendanceStudent, AttendanceStudent.id == AttendanceRecord.student_id).filter(AttendanceRecord.attendance_session_id == s.id).all()
    audits = db.query(AuditLog).filter(AuditLog.details_json.contains(session_id)).order_by(AuditLog.created_at.desc()).all()
    statuses = [str(r.status or "").upper() for r, _ in records]
    present_n = sum(1 for x in statuses if x in {"PRESENT", "MANUALLY_CONFIRMED"})
    not_seen_n = sum(1 for x in statuses if x in {"NOT_SEEN", "NOT_YET_SEEN", "ABSENT"})
    low_n = sum(1 for x in statuses if x == "LOW_CONFIDENCE")
    return {"session": {"total_not_seen_students": not_seen_n, "total_low_confidence": low_n, "id": s.id, "session_name": s.session_name, "source_type": s.source_type, "status": s.status, "started_at": s.started_at, "completed_at": s.completed_at, "total_registered_students": s.total_registered_students or 0, "total_present_students": s.total_present_students or 0, "total_unknown_faces": s.total_unknown_faces or 0}, "records": [{"id": r.id, "student_id": st.id, "student_code": st.student_code, "full_name": st.full_name, "status": r.status, "first_seen_time": r.first_seen_time, "last_seen_time": r.last_seen_time, "observation_count": r.observation_count or 0, "best_confidence": r.best_confidence, "average_confidence": r.average_confidence, "manually_confirmed": r.manually_confirmed} for r, st in records], "audit_logs": [{"action": a.action, "details": a.details_json, "created_at": a.created_at} for a in audits]}

@router.get("/sessions/{session_id}/report.csv")
def attendance_report_csv(session_id: str, db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    def safe(value):
        text = "" if value is None else str(value)
        return "'" + text if text[:1] in {"=", "+", "-", "@"} else text
    detail = attendance_session_detail(session_id, db, user); out = io.StringIO(); writer = csv.writer(out); writer.writerow(["Student", "Student ID", "Status", "First Seen", "Last Seen", "Observations", "Best Confidence", "Average Confidence", "Manually Confirmed"])
    for r in detail["records"]: writer.writerow([safe(r["full_name"]), safe(r["student_code"]), safe(r["status"]), r["first_seen_time"], r["last_seen_time"], r["observation_count"], r["best_confidence"], r["average_confidence"], r["manually_confirmed"]])
    return StreamingResponse(iter([out.getvalue()]), media_type="text/csv", headers={"Content-Disposition": f"attachment; filename=attendance-{session_id}.csv"})

def _record(record_id, db, user):
    row = db.query(AttendanceRecord).join(AttendanceSession).filter(AttendanceRecord.id == record_id, AttendanceSession.owner_id == user.id).first()
    if not row: raise HTTPException(404, "Attendance record not found")
    return row

@router.post("/records/{record_id}/confirm")
def confirm_record(record_id: str, db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    row = _record(record_id, db, user); row.status = "MANUALLY_CONFIRMED"; row.manually_confirmed = True
    _audit(db, user, "ATTENDANCE_RECORD_CONFIRMED", {"record_id": record_id}); db.commit(); return row

@router.post("/records/{record_id}/reject")
def reject_record(record_id: str, db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    row = _record(record_id, db, user); row.status = "REJECTED"; row.manually_confirmed = False
    _audit(db, user, "ATTENDANCE_RECORD_REJECTED", {"record_id": record_id}); db.commit(); return row

@router.patch("/records/{record_id}")
def update_record(record_id: str, status: str, db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    allowed = {"PRESENT", "ABSENT", "UNKNOWN", "LOW_CONFIDENCE", "MANUALLY_CONFIRMED", "REJECTED"}
    if status not in allowed: raise HTTPException(422, "Invalid attendance status")
    row = _record(record_id, db, user); row.status = status
    _audit(db, user, "ATTENDANCE_RECORD_STATUS_CHANGED", {"record_id": record_id, "status": status}); db.commit(); return row

