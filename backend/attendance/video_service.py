from __future__ import annotations
import json, threading, time
import os
from pathlib import Path
import cv2
from backend.database.session import SessionLocal
from backend.database.attendance_models import AttendanceSession, AttendanceRecord, AttendanceStudent, StudentFaceEmbedding
from backend.attendance.face_engine import get_attendance_engine, AttendanceModelUnavailable
from backend.attendance.live_manager import VideoAttendanceState, video_attendance

def process_video(session_id: str, owner_id: str, path: str):
    state = video_attendance[session_id]; db = SessionLocal(); started = time.perf_counter(); decode_ms = 0.0; recognition_ms = 0.0; db_ms = 0.0
    try:
        cap = cv2.VideoCapture(path)
        if not cap.isOpened(): raise ValueError("Video is corrupted or cannot be decoded")
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0; total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0); state.total_frames = total
        session = db.query(AttendanceSession).filter_by(id=session_id, owner_id=owner_id).first()
        rows = db.query(AttendanceStudent, StudentFaceEmbedding).join(StudentFaceEmbedding).filter(AttendanceStudent.owner_id == owner_id, AttendanceStudent.is_active.is_(True)).all()
        enrolled = [(s, json.loads(e.embedding_vector)) for s,e in rows]; observations = {}; low = {}; present = set(); unknown = 0
        analysis_fps = float(os.getenv("ATTENDANCE_VIDEO_ANALYSIS_FPS", "3"))
        interval = max(1, int(round(fps / analysis_fps))); engine = get_attendance_engine(); engine.require_available()
        frame_index = 0; sampled_frames = 0
        while True:
            t_decode = time.perf_counter(); ok, frame = cap.read(); decode_ms += (time.perf_counter() - t_decode) * 1000.0
            if not ok: break
            if frame_index % interval == 0:
                # Enrollment photos are embedded as RGB arrays (PIL). OpenCV decodes video as BGR, so convert
                # to RGB here; otherwise every video match scores lower and nobody reaches "known".
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                sampled_frames += 1
                state.sampled_frame_count = sampled_frames
                t_rec = time.perf_counter()
                state.recognition_call_count += 1
                try: results = engine.identify_many(frame_rgb, enrolled)
                except ValueError: results = []
                recognition_ms += (time.perf_counter() - t_rec) * 1000.0
                for result in results:
                    sid = result.get("student_id")
                    if result.get("status") == "UNKNOWN_PERSON": unknown += 1
                    if sid and result.get("status") == "LOW_CONFIDENCE_MATCH":
                        low.setdefault(sid, []).append(float(result.get("match_confidence", 0)))
                    if sid and result.get("status") == "KNOWN_STUDENT":
                        observations.setdefault(sid, []).append(float(result.get("match_confidence", 0)))
                        if len(observations[sid]) >= 3 and sid not in present:
                            present.add(sid)
                            vals = observations[sid]
                            db.add(AttendanceRecord(attendance_session_id=session_id, student_id=sid, status="PRESENT", first_seen_time=frame_index/fps, last_seen_time=frame_index/fps, observation_count=len(vals), best_confidence=max(vals), average_confidence=sum(vals)/len(vals)))
                        elif sid in present:
                            row = db.query(AttendanceRecord).filter_by(attendance_session_id=session_id, student_id=sid).first()
                            if row: row.last_seen_time = frame_index/fps; row.observation_count = len(observations[sid]); row.best_confidence = max(observations[sid]); row.average_confidence = sum(observations[sid])/len(observations[sid])
                if sampled_frames % 25 == 0:
                    t_db = time.perf_counter(); db.commit(); db_ms += (time.perf_counter() - t_db) * 1000.0
            frame_index += 1; state.processed_frames = frame_index; state.processing_fps = frame_index / max(0.001, time.perf_counter()-started)
            if state.cancel_requested: state.status = "CANCELLED"; break
        cap.release()
        # Every registered student gets a row so the teacher can review the whole class.
        seen_ids = {st.id for st, _ in enrolled}
        existing = {r.student_id for r in db.query(AttendanceRecord).filter_by(attendance_session_id=session_id).all()}
        for sid in seen_ids - existing:
            if sid in observations or sid in low:
                vals = observations.get(sid, []) + low.get(sid, [])
                db.add(AttendanceRecord(attendance_session_id=session_id, student_id=sid, status="LOW_CONFIDENCE", observation_count=len(vals), best_confidence=max(vals), average_confidence=sum(vals)/len(vals)))
            else:
                db.add(AttendanceRecord(attendance_session_id=session_id, student_id=sid, status="NOT_SEEN", observation_count=0))
        state.timing = {"video_total_ms": round((time.perf_counter()-started)*1000.0, 1), "frame_decode_ms": round(decode_ms, 1), "recognition_ms": round(recognition_ms, 1), "database_write_ms": round(db_ms, 1), "sampled_frame_count": sampled_frames, "recognition_call_count": state.recognition_call_count, "processing_fps": round(state.processing_fps, 2)}; session.status = state.status if state.status == "CANCELLED" else "COMPLETED"; session.completed_at = __import__('datetime').datetime.utcnow(); session.total_registered_students = len(enrolled); session.total_present_students = len(present); session.total_unknown_faces = unknown; session.timing_json = json.dumps(state.timing); t_db = time.perf_counter(); db.commit(); db_ms += (time.perf_counter() - t_db) * 1000.0
        if state.status != "CANCELLED": state.status = "COMPLETED"
    except AttendanceModelUnavailable as exc:
        state.status = "FAILED"; state.error = str(exc); db.query(AttendanceSession).filter_by(id=session_id).update({"status":"FAILED"}); db.commit()
    except Exception as exc:
        state.status = "FAILED"; state.error = str(exc)
        db.query(AttendanceSession).filter_by(id=session_id).update({"status":"FAILED"}); db.commit()
    finally: db.close()

def start_video(session_id, owner_id, path):
    threading.Thread(target=process_video, args=(session_id, owner_id, path), daemon=True).start()

