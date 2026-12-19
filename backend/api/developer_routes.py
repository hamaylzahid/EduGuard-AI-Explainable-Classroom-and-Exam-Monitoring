"""
Developer Console API.

Every route here requires a developer or admin account (enforced server side by
``require_developer_or_admin`` on the whole router). Teachers get HTTP 403 and the
frontend never links to these pages for them.

Sections: overview, diagnostics, component health, runtime settings (.env),
AI providers and API keys, users and roles, audit log and chatbot statistics.
The project-profile editor lives in ``chatbot_routes.py`` and is also developer-only.
"""
from __future__ import annotations

import datetime as dt
import importlib.metadata
import importlib.util
import json
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any, Literal, Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import JSONResponse
from pydantic import BaseModel, EmailStr, Field
from sqlalchemy import func, text
from sqlalchemy.orm import Session

from backend.auth.dependencies import require_developer_or_admin
from backend.auth.security import hash_password
from backend.config import env_manager
from backend.config.settings import ANALYSIS_PROFILE_PRESETS, BASE_DIR, Settings, settings
from backend.database.attendance_models import AttendanceSession, AttendanceStudent
from backend.database.models import AuditLog, ClassRoom, MonitoringSession, RiskEvent, User
from backend.database.session import get_db

router = APIRouter(prefix="/developer", tags=["developer"], dependencies=[Depends(require_developer_or_admin)])

_PROCESS_STARTED = time.time()
ROLES = ("teacher", "developer", "admin")


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #

def _defaults() -> dict[str, Any]:
    """Built-in default of every setting, read from the Settings class (pydantic v1 or v2)."""
    fields = getattr(Settings, "model_fields", None) or getattr(Settings, "__fields__", {})
    out: dict[str, Any] = {}
    for name, info in fields.items():
        default = getattr(info, "default", None)
        if type(default).__name__ == "PydanticUndefinedType":
            continue
        out[name] = default
    return out


def _env_path() -> Path:
    return env_manager.resolve_env_path(BASE_DIR)


def _audit(db: Session, user: User, action: str, details: dict) -> None:
    db.add(AuditLog(actor_id=user.id, action=action, details_json=json.dumps(details)))
    db.commit()


def _resolve(path_str: str) -> Path:
    path = Path(path_str)
    if path.is_absolute() or path.exists():
        return path
    return BASE_DIR / path


def _dir_stats(path_str: str, max_files: int = 20000) -> dict:
    path = _resolve(path_str)
    if not path.exists():
        return {"exists": False, "files": 0, "size_mb": 0.0}
    files = size = 0
    for root, _dirs, names in os.walk(path):
        for name in names:
            files += 1
            try:
                size += os.path.getsize(os.path.join(root, name))
            except OSError:
                pass
            if files >= max_files:
                return {"exists": True, "files": files, "size_mb": round(size / 1048576, 1), "truncated": True}
    return {"exists": True, "files": files, "size_mb": round(size / 1048576, 1)}


def _package_version(name: str) -> Optional[str]:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _cuda_available() -> Optional[bool]:
    torch = sys.modules.get("torch")  # do not import torch just for a status page
    if torch is None:
        return None
    try:
        return bool(torch.cuda.is_available())
    except Exception:  # noqa: BLE001
        return None


def _model_paths() -> dict[str, str]:
    return {
        "pose": settings.eduguard_pose_model,
        "behavior": settings.eduguard_cba_model,
        "objects": settings.eduguard_od_model,
        "fast_pose": settings.fast_cpu_pose_model,
        "phone_fallback": settings.phone_fallback_model,
    }


def _providers_configured() -> list[str]:
    configured = []
    if settings.gemini_api_key:
        configured.append("gemini")
    if settings.groq_api_key:
        configured.append("groq")
    if settings.llama_base_url:
        configured.append("llama")
    return configured


def _attendance_engine_status() -> dict:
    try:
        from backend.attendance.face_engine import get_attendance_engine

        status = get_attendance_engine().status
        return {"available": bool(status.available), "detector": status.detector, "embedder": status.embedder, "reason": status.reason}
    except Exception as exc:  # noqa: BLE001 - status page must never crash
        return {"available": False, "detector": "", "embedder": "", "reason": str(exc)[:200]}


# --------------------------------------------------------------------------- #
# overview / diagnostics / components
# --------------------------------------------------------------------------- #

@router.get("/overview")
def overview(db: Session = Depends(get_db)):
    defaults = _defaults()
    env_path = _env_path()
    models = {role: Path(_resolve(p)).exists() for role, p in _model_paths().items()}

    warnings: list[dict] = []
    if settings.secret_key == defaults.get("secret_key"):
        warnings.append({"level": "warning", "text": "SECRET_KEY is still the development placeholder. Set a long random value before sharing the system.", "link": "dev-settings.html#general"})
    if settings.environment == "production" and settings.debug:
        warnings.append({"level": "warning", "text": "Debug mode is on while ENVIRONMENT is production.", "link": "dev-settings.html#general"})
    for role in ("pose", "objects", "behavior"):
        if not models[role]:
            warnings.append({"level": "warning", "text": f"The {role} model file was not found at its configured path.", "link": "dev-models.html"})
    if not _providers_configured():
        warnings.append({"level": "info", "text": "No LLM provider is configured, so alert explanations use the deterministic fallback.", "link": "dev-providers.html"})
    if not env_path.exists():
        warnings.append({"level": "info", "text": "No .env file exists yet. Saving a setting in the console will create one.", "link": "dev-settings.html"})
    if "*" in settings.cors_origins:
        warnings.append({"level": "info", "text": "CORS allows every origin.", "link": "dev-settings.html#general"})

    role_counts = {role or "teacher": n for role, n in db.query(User.role, func.count(User.id)).group_by(User.role).all()}
    db_size_mb = None
    if settings.database_url.startswith("sqlite:///"):
        db_file = Path(settings.database_url.replace("sqlite:///", "", 1))
        if db_file.exists():
            db_size_mb = round(db_file.stat().st_size / 1048576, 2)

    return {
        "service": {
            "name": settings.app_name,
            "environment": settings.environment,
            "debug": settings.debug,
            "uptime_seconds": int(time.time() - _PROCESS_STARTED),
            "python": platform.python_version(),
            "platform": platform.platform(),
            "database": settings.database_url.split(":", 1)[0],
            "database_size_mb": db_size_mb,
            "env_file": {"name": env_path.name, "exists": env_path.exists()},
        },
        "counts": {
            "users": sum(role_counts.values()),
            "users_by_role": role_counts,
            "classes": db.query(func.count(ClassRoom.id)).scalar() or 0,
            "sessions": db.query(func.count(MonitoringSession.id)).scalar() or 0,
            "events": db.query(func.count(RiskEvent.id)).scalar() or 0,
            "attendance_students": db.query(func.count(AttendanceStudent.id)).scalar() or 0,
            "attendance_sessions": db.query(func.count(AttendanceSession.id)).scalar() or 0,
        },
        "runtime": {"device": settings.inference_device, "profile": settings.analysis_profile, "cuda_available": _cuda_available()},
        "models": models,
        "providers_configured": _providers_configured(),
        "storage": {
            "uploads": _dir_stats(settings.upload_dir),
            "evidence": _dir_stats(settings.evidence_dir),
            "output_videos": _dir_stats(settings.output_video_dir),
            "reports": _dir_stats(settings.reports_dir),
        },
        "packages": {name: _package_version(name) for name in (
            "fastapi", "uvicorn", "sqlalchemy", "pydantic", "ultralytics", "torch", "opencv-python", "onnxruntime", "insightface", "numpy")},
        "warnings": warnings,
    }


@router.get("/diagnostics")
def diagnostics():
    """Runtime information (moved here from main.py so it is developer-only)."""
    return {
        "runtime": {"device": settings.inference_device, "profile": settings.analysis_profile, "environment": settings.environment},
        "profile_presets": ANALYSIS_PROFILE_PRESETS,
        "models": [
            {"role": role, "configured_path": path, "name": Path(path).stem, "available": _resolve(path).exists(),
             "size_mb": round(_resolve(path).stat().st_size / 1048576, 1) if _resolve(path).exists() else None}
            for role, path in _model_paths().items()
        ],
        "scheduling": {
            "pose_interval": settings.pose_interval,
            "object_detection_interval": settings.object_detection_interval,
            "tracker_interval": settings.tracker_update_interval,
            "behavior_update_rate_hz": settings.behavior_update_rate,
            "max_inference_dimension": settings.inference_max_dimension,
            "attendance_video_analysis_fps": float(os.getenv("ATTENDANCE_VIDEO_ANALYSIS_FPS", "3")),
        },
        "temporal": {"buffer_seconds": settings.temporal_buffer_seconds, "min_persistence_seconds": settings.temporal_min_persistence_seconds, "min_occurrences": settings.temporal_min_occurrences},
        "risk": {"medium": settings.risk_threshold_medium, "high": settings.risk_threshold_high, "critical": settings.risk_threshold_critical},
    }


@router.get("/components")
def components(db: Session = Depends(get_db)):
    """Health of every block in the architecture diagram."""
    def model(role: str, key: str, name: str, layer: str, description: str):
        path = _model_paths()[key]
        exists = _resolve(path).exists()
        return {"id": role, "layer": layer, "name": name, "description": description,
                "status": "ready" if exists else "missing", "detail": Path(path).name}

    db_ok = True
    try:
        db.execute(text("SELECT 1"))
    except Exception:  # noqa: BLE001
        db_ok = False
    attendance = _attendance_engine_status()
    providers = _providers_configured()
    tracker_ready = importlib.util.find_spec("ultralytics") is not None
    return {"components": [
        {"id": "api", "layer": "Backend", "name": "FastAPI service", "description": "REST routes, WebSockets and authentication.", "status": "ready", "detail": f"{settings.environment} mode"},
        {"id": "database", "layer": "Backend", "name": "Database", "description": "Users, sessions, tracks, events, reviews and attendance.", "status": "ready" if db_ok else "error", "detail": settings.database_url.split(":", 1)[0]},
        model("pose", "pose", "YOLO11 pose estimator", "Inference", "Primary person detection and 17 keypoints."),
        model("objects", "objects", "EduGuard object detector", "Inference", "Phones and other classroom objects."),
        model("behavior", "behavior", "EduGuard CBA classifier", "Inference", "Supplementary crop behavior classifier (never overrides pose)."),
        {"id": "tracker", "layer": "Inference", "name": "ByteTrack tracker", "description": "Frame-to-frame identity continuity.", "status": "ready" if tracker_ready else "missing", "detail": "ultralytics" if tracker_ready else "ultralytics not installed"},
        {"id": "attendance", "layer": "Attendance", "name": "SCRFD + ArcFace engine", "description": "Face detection and recognition, isolated from monitoring.", "status": "ready" if attendance["available"] else "unavailable", "detail": attendance["reason"] or f"{attendance['detector']} / {attendance['embedder']}"},
        {"id": "rag", "layer": "Reasoning", "name": "Policy explanations (RAG)", "description": "Optional LLM explanations with a deterministic fallback.", "status": "ready" if providers else "optional", "detail": ", ".join(providers) if providers else "deterministic fallback only"},
        {"id": "assistant", "layer": "Reasoning", "name": "Project assistant", "description": "Curated project knowledge and teacher guide.", "status": "ready", "detail": "rule-based retrieval"},
    ]}


# --------------------------------------------------------------------------- #
# runtime settings (.env)
# --------------------------------------------------------------------------- #

class SettingsUpdate(BaseModel):
    values: dict[str, Any] = Field(default_factory=dict)
    clear: list[str] = Field(default_factory=list)


@router.get("/settings")
def get_settings():
    path = _env_path()
    probe = path if path.exists() else path.parent
    return {
        "env_file": {"name": path.name, "exists": path.exists(), "writable": os.access(probe, os.W_OK)},
        "groups": env_manager.describe(settings, path, _defaults()),
    }


@router.put("/settings")
def update_settings(payload: SettingsUpdate, db: Session = Depends(get_db), user: User = Depends(require_developer_or_admin)):
    result = env_manager.apply_updates(settings, _env_path(), payload.values, payload.clear)
    if not result["ok"]:
        summary = "; ".join(f"{k}: {v}" for k, v in list(result["errors"].items())[:4])
        return JSONResponse(status_code=422, content={"detail": f"Some values are not valid - {summary}", "errors": result["errors"]})
    if result["changed"]:
        _audit(db, user, "SETTINGS_UPDATED", {"changed": result["changed"], "restart_required": result["restart_required"]})
    return result


@router.post("/settings/{key}/reset")
def reset_setting(key: str, db: Session = Depends(get_db), user: User = Depends(require_developer_or_admin)):
    result = env_manager.reset_key(settings, _env_path(), key.upper(), _defaults())
    if not result["ok"]:
        raise HTTPException(status_code=404, detail="Unknown setting")
    if result["changed"]:
        _audit(db, user, "SETTINGS_RESET", {"changed": result["changed"], "restart_required": result["restart_required"]})
    return result


# --------------------------------------------------------------------------- #
# AI providers and API keys
# --------------------------------------------------------------------------- #

def _provider_rows() -> list[dict]:
    return [
        {"name": "gemini", "label": "Google Gemini", "order": 1, "role": "Primary", "configured": bool(settings.gemini_api_key),
         "model": settings.gemini_model, "key_preview": env_manager.mask_secret(settings.gemini_api_key), "needs_key": True,
         "key_field": "GEMINI_API_KEY", "model_field": "GEMINI_MODEL", "package": "google-generativeai"},
        {"name": "groq", "label": "Groq", "order": 2, "role": "Fallback 1", "configured": bool(settings.groq_api_key),
         "model": settings.groq_model, "key_preview": env_manager.mask_secret(settings.groq_api_key), "needs_key": True,
         "key_field": "GROQ_API_KEY", "model_field": "GROQ_MODEL", "package": "groq"},
        {"name": "llama", "label": "Llama (Ollama-compatible)", "order": 3, "role": "Fallback 2", "configured": bool(settings.llama_base_url),
         "model": settings.llama_model, "base_url": settings.llama_base_url or "", "needs_key": False,
         "key_field": "LLAMA_BASE_URL", "model_field": "LLAMA_MODEL", "package": "requests"},
    ]


@router.get("/providers")
def providers():
    return {"timeout_seconds": settings.llm_timeout_seconds, "providers": _provider_rows()}


@router.post("/providers/{name}/test")
def test_provider(name: str, db: Session = Depends(get_db), user: User = Depends(require_developer_or_admin)):
    from backend.rag.providers import GeminiProvider, GroqProvider, LlamaProvider

    builders = {
        "gemini": lambda: (GeminiProvider(settings.gemini_api_key, settings.gemini_model), settings.gemini_api_key),
        "groq": lambda: (GroqProvider(settings.groq_api_key, settings.groq_model), settings.groq_api_key),
        "llama": lambda: (LlamaProvider(settings.llama_base_url, settings.llama_model), None),
    }
    if name not in builders:
        raise HTTPException(status_code=404, detail="Unknown provider")
    provider, secret = builders[name]()
    if not provider.is_configured():
        return {"ok": False, "status": "not_configured", "message": "Add the key (or URL) first, then test again."}
    started = time.monotonic()
    try:
        reply = provider.generate("Reply with the single word: ready", settings.llm_timeout_seconds)
        result = {"ok": True, "status": "ok", "latency_ms": int((time.monotonic() - started) * 1000), "message": "The provider answered.", "reply_preview": (reply or "").strip()[:60]}
    except ImportError as exc:
        result = {"ok": False, "status": "package_missing", "message": f"A Python package is missing on the server: {exc}"}
    except Exception as exc:  # noqa: BLE001
        text = str(exc)
        if secret:
            text = text.replace(secret, "***")
        result = {"ok": False, "status": "failed", "latency_ms": int((time.monotonic() - started) * 1000), "message": text[:300]}
    _audit(db, user, "PROVIDER_TESTED", {"provider": name, "ok": result["ok"]})
    return result


# --------------------------------------------------------------------------- #
# users and roles
# --------------------------------------------------------------------------- #

class DevUserCreate(BaseModel):
    email: EmailStr
    password: str = Field(min_length=8, max_length=128)
    full_name: Optional[str] = Field(default=None, max_length=120)
    role: Literal["teacher", "developer", "admin"] = "teacher"


class RoleChange(BaseModel):
    role: Literal["teacher", "developer", "admin"]


class PasswordReset(BaseModel):
    password: str = Field(min_length=8, max_length=128)


def _role(user: User) -> str:
    return (user.role or "teacher").lower()


def _user_row(user: User) -> dict:
    return {"id": user.id, "email": user.email, "full_name": user.full_name, "role": _role(user),
            "created_at": user.created_at.isoformat() if user.created_at else None}


def _require_admin_for(actor: User, *roles: str) -> None:
    if any(r == "admin" for r in roles) and _role(actor) != "admin":
        raise HTTPException(status_code=403, detail="Only an admin can create, grant, revoke or change admin accounts.")


@router.get("/users")
def list_users(db: Session = Depends(get_db)):
    users = db.query(User).order_by(User.created_at.desc()).all()
    return {"users": [_user_row(u) for u in users]}


@router.post("/users", status_code=201)
def create_user(payload: DevUserCreate, db: Session = Depends(get_db), actor: User = Depends(require_developer_or_admin)):
    _require_admin_for(actor, payload.role)
    if db.query(User).filter(User.email == payload.email).first():
        raise HTTPException(status_code=409, detail="Email already registered")
    user = User(email=payload.email, hashed_password=hash_password(payload.password), full_name=payload.full_name, role=payload.role)
    db.add(user)
    db.commit()
    db.refresh(user)
    _audit(db, actor, "USER_CREATED", {"user_id": user.id, "role": payload.role})
    return _user_row(user)


@router.patch("/users/{user_id}/role")
def change_role(user_id: str, payload: RoleChange, db: Session = Depends(get_db), actor: User = Depends(require_developer_or_admin)):
    target = db.query(User).filter(User.id == user_id).first()
    if target is None:
        raise HTTPException(status_code=404, detail="User not found")
    if target.id == actor.id:
        raise HTTPException(status_code=400, detail="You cannot change your own role. Ask another admin.")
    _require_admin_for(actor, payload.role, _role(target))
    previous = _role(target)
    if previous == "admin" and payload.role != "admin":
        admins = db.query(func.count(User.id)).filter(func.lower(User.role) == "admin").scalar() or 0
        if admins <= 1:
            raise HTTPException(status_code=400, detail="This is the last admin account and cannot be demoted.")
    target.role = payload.role
    db.commit()
    _audit(db, actor, "USER_ROLE_CHANGED", {"user_id": target.id, "from": previous, "to": payload.role})
    return _user_row(target)


@router.post("/users/{user_id}/reset-password")
def reset_password(user_id: str, payload: PasswordReset, db: Session = Depends(get_db), actor: User = Depends(require_developer_or_admin)):
    target = db.query(User).filter(User.id == user_id).first()
    if target is None:
        raise HTTPException(status_code=404, detail="User not found")
    _require_admin_for(actor, _role(target))
    target.hashed_password = hash_password(payload.password)
    db.commit()
    _audit(db, actor, "USER_PASSWORD_RESET", {"user_id": target.id})
    return {"status": "password_updated"}


# --------------------------------------------------------------------------- #
# data retention
# --------------------------------------------------------------------------- #

@router.get("/retention")
def retention_preview(db: Session = Depends(get_db)):
    """What the retention job WOULD delete right now (nothing is deleted)."""
    from backend.services.retention import run_retention
    return run_retention(db, dry_run=True)


@router.post("/retention/run")
def retention_run(db: Session = Depends(get_db), user: User = Depends(require_developer_or_admin)):
    """Run the retention job now (it also runs automatically at start-up and every 24 hours)."""
    from backend.services.retention import run_retention
    return run_retention(db, dry_run=False, actor_id=user.id)


# --------------------------------------------------------------------------- #
# audit log and assistant statistics
# --------------------------------------------------------------------------- #

@router.get("/audit")
def audit_log(limit: int = Query(50, ge=1, le=200), offset: int = Query(0, ge=0), action: Optional[str] = None, db: Session = Depends(get_db)):
    query = db.query(AuditLog)
    if action:
        query = query.filter(AuditLog.action == action)
    total = query.count()
    rows = query.order_by(AuditLog.created_at.desc()).offset(offset).limit(limit).all()
    actor_ids = {r.actor_id for r in rows if r.actor_id}
    actors = {u.id: u.email for u in db.query(User).filter(User.id.in_(actor_ids)).all()} if actor_ids else {}
    actions = [a for (a,) in db.query(AuditLog.action).distinct().order_by(AuditLog.action).all()]
    return {
        "total": total, "limit": limit, "offset": offset, "actions": actions,
        "items": [{
            "id": r.id, "action": r.action, "actor": actors.get(r.actor_id, r.actor_id or "system"),
            "details": (r.details_json or "")[:400], "created_at": r.created_at.isoformat() if r.created_at else None,
        } for r in rows],
    }


@router.get("/chatbot/stats")
def chatbot_stats(db: Session = Depends(get_db)):
    from backend.chatbot.knowledge import KNOWLEDGE
    from backend.chatbot.service import knowledge_status

    since = dt.datetime.utcnow() - dt.timedelta(hours=24)

    def count(action: str, recent: bool = False) -> int:
        query = db.query(func.count(AuditLog.id)).filter(AuditLog.action == action)
        if recent:
            query = query.filter(AuditLog.created_at >= since)
        return query.scalar() or 0

    kinds: dict[str, int] = {}
    for doc in KNOWLEDGE:
        kind = doc.get("kind", "project")
        kinds[kind] = kinds.get(kind, 0) + 1
    return {
        "knowledge": {**knowledge_status(), "entries_by_kind": kinds},
        "queries": {"total": count("CHATBOT_QUERY"), "last_24h": count("CHATBOT_QUERY", True),
                    "rejected": count("CHATBOT_QUERY_REJECTED"), "feedback": count("CHATBOT_FEEDBACK")},
    }
