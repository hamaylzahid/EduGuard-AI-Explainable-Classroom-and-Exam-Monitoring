from __future__ import annotations

import asyncio
import os
from pathlib import Path

from fastapi import FastAPI, Depends
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import func, text

from backend.api.auth_routes import router as auth_router
from backend.api.class_routes import router as class_router
from backend.api.event_routes import router as event_router
from backend.api.rag_routes import router as rag_router
from backend.api.schemas import HealthOut
from backend.api.session_routes import router as session_router
from backend.api.video_routes import router as video_router
from backend.api.pose_primary_video_routes import router as pose_primary_video_router
from backend.api.live_routes import router as live_router
from backend.api.attendance_routes import router as attendance_router
from backend.api.ws_routes import router as ws_router
from backend.api.chatbot_routes import router as chatbot_router
from backend.api.developer_routes import router as developer_router
from backend.config.settings import BASE_DIR, settings, ANALYSIS_PROFILE_PRESETS
from backend.database.session import SessionLocal, init_db
from backend.services.ws_manager import set_main_loop

from fastapi.staticfiles import StaticFiles

app = FastAPI(title=settings.app_name)

# Only the configured origins (CORS_ORIGINS in .env) plus localhost for development may call the API from a
# browser. Any other website is refused, so a page on the internet cannot talk to a teacher's session.
_cors_origins = [o.strip() for o in settings.cors_origins.split(",") if o.strip() and o.strip() != "*"]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

frontend_dir = BASE_DIR / "frontend"
if frontend_dir.exists():
    app.mount("/frontend", StaticFiles(directory=str(frontend_dir), html=True), name="frontend")

app.include_router(auth_router)
app.include_router(class_router)
app.include_router(session_router)
app.include_router(event_router)
app.include_router(rag_router)
app.include_router(video_router)
app.include_router(pose_primary_video_router)
app.include_router(live_router)
app.include_router(attendance_router)
app.include_router(ws_router)
app.include_router(chatbot_router)
app.include_router(developer_router)


def _ensure_openh264_windows():
    import sys
    if sys.platform != "win32":
        return
    from pathlib import Path
    dll_name = "openh264-2.5.0-win64.dll"
    # Check in cwd and in venv/Scripts
    target_locations = [Path(dll_name), BASE_DIR / dll_name, BASE_DIR / "venv" / "Scripts" / dll_name]
    if any(loc.exists() for loc in target_locations):
        return
    try:
        import bz2
        import urllib.request
        import logging
        log = logging.getLogger("eduguard.main")
        url = f"https://github.com/cisco/openh264/releases/download/v2.5.0/{dll_name}.bz2"
        log.info("Downloading Cisco OpenH264 library for native browser H.264 video encoding...")
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=12) as resp:
            compressed = resp.read()
            decompressed = bz2.decompress(compressed)
            (BASE_DIR / dll_name).write_bytes(decompressed)
            log.info("OpenH264 library installed successfully at %s", BASE_DIR / dll_name)
    except Exception as exc:
        pass


def _limit_cpu_threads() -> None:
    """Keep two cores free. Analysis runs on the same computer as the browser; if the models take every core the
    camera picture and the page freeze, which looked like the live feed being stuck."""
    import os

    n = settings.inference_threads or max(1, (os.cpu_count() or 4) - 2)
    try:
        import torch

        torch.set_num_threads(n)
    except Exception:  # noqa: BLE001 - torch is optional at import time
        pass
    try:
        import cv2

        cv2.setNumThreads(n)
    except Exception:  # noqa: BLE001
        pass


def _recover_interrupted_sessions() -> None:
    """Live and video jobs only exist in memory. After a restart nothing can still be running, so any session
    left as RUNNING/UPLOADED would sit in History forever. Mark them honestly."""
    import datetime as dt
    import logging
    from backend.database.attendance_models import AttendanceSession
    from backend.database.models import MonitoringSession

    log = logging.getLogger("eduguard.main")
    db = SessionLocal()
    try:
        now = dt.datetime.utcnow()
        attendance = db.query(AttendanceSession).filter(AttendanceSession.status.in_(["RUNNING", "UPLOADED"])).all()
        for row in attendance:
            row.status = "INTERRUPTED"
            row.completed_at = row.completed_at or now
        monitoring = db.query(MonitoringSession).filter(MonitoringSession.status == "RUNNING").all()
        for row in monitoring:
            # A live (webcam) session keeps everything analysed so far; an uploaded video that never finished has no result.
            row.status = "FAILED" if row.source_type == "UPLOADED_VIDEO" else "COMPLETED"
            row.ended_at = row.ended_at or now
        db.commit()
        if attendance or monitoring:
            log.warning("Recovered %d attendance and %d monitoring session(s) left running by a restart.", len(attendance), len(monitoring))
    except Exception:  # noqa: BLE001 - recovery must never stop the app from starting
        db.rollback()
    finally:
        db.close()


async def _retention_loop() -> None:
    """Enforce the data-retention settings at start-up and then once a day."""
    import logging
    from backend.services.retention import run_retention

    log = logging.getLogger("eduguard.main")
    while True:
        def _run():
            db = SessionLocal()
            try:
                run_retention(db)
            finally:
                db.close()
        try:
            await asyncio.to_thread(_run)
        except Exception as exc:  # noqa: BLE001
            log.warning("Retention run failed: %s", exc)
        await asyncio.sleep(24 * 3600)


@app.on_event("startup")
async def on_startup():
    _ensure_openh264_windows()
    init_db()
    # Captured here (an async function actually awaited on the running
    # loop during lifespan startup) rather than via asyncio.get_event_loop()
    # from a sync request handler or background thread later, which raises
    # "no current event loop" on Python 3.12+ outside the main thread.
    set_main_loop(asyncio.get_running_loop())
    _limit_cpu_threads()
    _recover_interrupted_sessions()
    asyncio.create_task(_retention_loop())
    # The Developer Console is only reachable by developer/admin accounts. Registration
    # always creates teachers, so remind the operator how to create the first admin.
    try:
        from backend.database.models import User

        db = SessionLocal()
        try:
            privileged = db.query(func.count(User.id)).filter(func.lower(User.role).in_(("developer", "admin"))).scalar() or 0
        finally:
            db.close()
        if privileged == 0:
            import logging
            logging.getLogger("eduguard.main").warning(
                "No developer/admin account exists. Create one with: python -m backend.tools.create_admin --email you@example.com"
            )
    except Exception:
        pass
    # Attendance-only warm-up: prevents the first identification request from
    # paying ArcFace/SCRFD model initialization cost. Failure is non-fatal;
    # the Attendance UI reports the explicit unavailable state.
    try:
        from backend.attendance.face_engine import get_attendance_engine
        get_attendance_engine().warmup()
    except Exception:
        pass


@app.get("/health", response_model=HealthOut)
def health():
    db_ok = True
    try:
        db = SessionLocal()
        db.execute(text("SELECT 1"))
        db.close()
    except Exception:
        db_ok = False

    configured = []
    if settings.gemini_api_key:
        configured.append("gemini")
    if settings.groq_api_key:
        configured.append("groq")
    if settings.llama_base_url:
        configured.append("llama")

    return HealthOut(
        status="ok" if db_ok else "degraded",
        environment=settings.environment,
        database_reachable=db_ok,
        llm_providers_configured=configured,
    )
