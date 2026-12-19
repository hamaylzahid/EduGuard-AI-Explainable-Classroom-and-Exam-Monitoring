"""
Developer-console settings manager: a validated, audited way to edit the same
values that live in the project's ``.env`` file.

Design rules
------------
* Only the fields listed in :data:`FIELDS` can be edited. Anything else in the
  ``.env`` file (comments, unrelated keys, ordering) is preserved untouched.
* Every value is validated (type, range, choices, URL/CSV format) *before* the
  file is written; if any value is invalid nothing is written.
* Secrets (API keys, SECRET_KEY) are never returned to the browser. The API only
  reports whether one is configured and a short masked preview.
* The file is written atomically and the previous version is kept as ``.env.bak``.
* Fields marked ``restart=True`` are saved to ``.env`` but are not applied to the
  running process (models, device, directories, CORS and similar are read once at
  startup). Every other field is applied live as well.

This module is deliberately independent of FastAPI/pydantic so it can be tested
on its own.
"""
from __future__ import annotations

import os
import re
import tempfile
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Optional

MAX_VALUE_LENGTH = 500
SECRET_PLACEHOLDER = "••••"

# --------------------------------------------------------------------------- #
# Field registry
# --------------------------------------------------------------------------- #

GROUPS = [
    {"id": "general", "title": "General & security", "description": "Environment, sign-in lifetime and network access."},
    {"id": "models", "title": "Models & device", "description": "Weight files and the compute device. Models are loaded once, so these need a restart."},
    {"id": "processing", "title": "Processing & performance", "description": "How often each model runs. Applies to new sessions."},
    {"id": "risk", "title": "Behavior & risk policy", "description": "Thresholds that turn observations into risk events. These are policy decisions: record why you change them."},
    {"id": "tracking", "title": "Tracking & evidence", "description": "Identity stitching, label smoothing and evidence clip length."},
    {"id": "storage", "title": "Uploads, storage & retention", "description": "Upload limits, folders and how long personal data is kept."},
    {"id": "providers", "title": "AI providers & API keys", "description": "Optional LLM providers for policy explanations (Gemini, then Groq, then Llama)."},
]


def _f(key: str, group: str, label: str, help: str, type: str = "str", *, restart: bool = False,
       secret: bool = False, choices: Optional[list[str]] = None, minimum: Optional[float] = None,
       maximum: Optional[float] = None, validator: Optional[str] = None, danger: bool = False,
       optional: bool = False) -> dict:
    return {
        "key": key, "attr": key.lower(), "group": group, "label": label, "help": help, "type": type,
        "restart": restart, "secret": secret, "choices": choices, "min": minimum, "max": maximum,
        "validator": validator, "danger": danger, "optional": optional,
    }


FIELDS: list[dict] = [
    # ---- general ----
    _f("ENVIRONMENT", "general", "Environment", "development, testing or production. Production should use a strong SECRET_KEY and HTTPS.",
       "choice", restart=True, choices=["development", "testing", "production"]),
    _f("DEBUG", "general", "Debug mode", "Verbose framework behaviour. Turn off outside development.", "bool", restart=True),
    _f("ACCESS_TOKEN_EXPIRE_MINUTES", "general", "Sign-in lifetime (minutes)", "How long a login stays valid. Default 480 (8 hours).",
       "int", minimum=5, maximum=10080),
    _f("CORS_ORIGINS", "general", "Allowed browser origins", "Comma-separated list of origins that may call the API, e.g. http://127.0.0.1:5500.",
       "str", restart=True, validator="cors"),
    _f("SECRET_KEY", "general", "JWT secret key", "Signs every login token. Changing it signs everyone out. Use 32+ random characters.",
       "secret", restart=True, secret=True, danger=True, minimum=16),
    # ---- models ----
    _f("EDUGUARD_POSE_MODEL", "models", "Pose model (standard)", "YOLO11 pose weights used by balanced_cpu and high_accuracy.", "path", restart=True),
    _f("FAST_CPU_POSE_MODEL", "models", "Pose model (fast CPU)", "Smaller pose weights used by fast_cpu; falls back to the standard model if missing.", "path", restart=True),
    _f("EDUGUARD_OD_MODEL", "models", "Object detector", "EduGuard-OD weights for phones and other classroom objects.", "path", restart=True),
    _f("FAST_CPU_OD_MODEL", "models", "Object detector (fast CPU)", "Object detector used by the fast_cpu profile.", "path", restart=True),
    _f("EDUGUARD_CBA_MODEL", "models", "Behavior classifier (CBA)", "Supplementary crop behavior classifier. Never overrides the pose-based label.", "path", restart=True),
    _f("PHONE_FALLBACK_MODEL", "models", "Phone fallback model", "Optional generic YOLO weights used if the object detector is missing.", "path", restart=True),
    _f("INFERENCE_DEVICE", "models", "Inference device", "cpu or cuda. cuda needs a compatible GPU and PyTorch build.", "choice", restart=True, choices=["cpu", "cuda"]),
    _f("INFERENCE_THREADS", "processing", "CPU threads for analysis", "0 = automatic (all cores except two). Lower it if the screen freezes while analysing; raise it for speed on a dedicated server.", "int", restart=True, minimum=0, maximum=64),
    _f("LIVE_FAST_POSE_ON_CPU", "processing", "Fast pose model for live camera (CPU)", "Uses the light pose model for live camera when running on CPU. Much faster, slightly less precise keypoints.", "bool", restart=False),
    _f("DEVELOPER_SIGNUP_CODE", "general", "Developer sign-up code", "Anyone who knows this code can create a developer account from the sign-up page. Leave empty to disable.",
       "secret", secret=True, danger=True),
    _f("ENABLE_HALF_PRECISION", "models", "FP16 half precision", "GPU only; ignored on CPU.", "bool", restart=True),
    _f("ENABLE_GPU_ACCELERATION", "models", "GPU acceleration", "Use the GPU if available.", "bool", restart=True),
    # ---- processing ----
    _f("ANALYSIS_PROFILE", "processing", "Default CPU profile", "Used when a session does not choose one. fast_cpu is quickest, high_accuracy is slowest.",
       "choice", choices=["fast_cpu", "balanced_cpu", "high_accuracy"]),
    _f("INFERENCE_MAX_DIMENSION", "processing", "Max inference size (px)", "Frames are scaled down to this longest side before inference.", "int", minimum=160, maximum=2048),
    _f("POSE_INTERVAL", "processing", "Pose every N frames", "1 = every frame. Higher is faster but less responsive.", "int", minimum=1, maximum=30),
    _f("OBJECT_DETECTION_INTERVAL", "processing", "Objects every N frames", "How often the object detector runs.", "int", minimum=1, maximum=60),
    _f("TRACKER_UPDATE_INTERVAL", "processing", "Tracker every N frames", "Tracking normally updates every frame.", "int", minimum=1, maximum=10),
    _f("INFERENCE_STRIDE", "processing", "Frame stride", "1 = every frame, 2 = every second frame, and so on.", "int", minimum=1, maximum=10),
    _f("BEHAVIOR_UPDATE_RATE", "processing", "Behavior update rate (Hz)", "Target frequency of the behavior engine.", "float", minimum=1, maximum=60),
    _f("POSE_PRIMARY_PERSON_CONFIDENCE", "processing", "Person confidence threshold", "Lower recovers small/distant people but adds noise. 0.15 is the current default.", "float", minimum=0.01, maximum=0.95),
    _f("DB_BATCH_SIZE", "processing", "Database batch size", "Rows written per batch for state snapshots.", "int", minimum=1, maximum=5000),
    # ---- risk ----
    _f("RISK_THRESHOLD_MEDIUM", "risk", "Medium risk threshold", "Score (0-1) at which an event becomes MEDIUM.", "float", minimum=0, maximum=1, validator="risk_order"),
    _f("RISK_THRESHOLD_HIGH", "risk", "High risk threshold", "Score (0-1) at which an event becomes HIGH.", "float", minimum=0, maximum=1, validator="risk_order"),
    _f("RISK_THRESHOLD_CRITICAL", "risk", "Critical risk threshold", "Score (0-1) at which an event becomes CRITICAL.", "float", minimum=0, maximum=1, validator="risk_order"),
    _f("TEMPORAL_BUFFER_SECONDS", "risk", "Temporal buffer (s)", "How much history the temporal engine keeps.", "float", minimum=5, maximum=300),
    _f("TEMPORAL_MIN_PERSISTENCE_SECONDS", "risk", "Minimum persistence (s)", "A behavior must last this long before it can raise risk.", "float", minimum=0.5, maximum=120),
    _f("TEMPORAL_MIN_OCCURRENCES", "risk", "Minimum occurrences", "Repeats within the buffer before escalation.", "int", minimum=1, maximum=50),
    _f("RISK_DECAY_HALF_LIFE_SECONDS", "risk", "Risk decay half-life (s)", "How fast risk fades when behavior stops.", "float", minimum=1, maximum=300),
    _f("EVENT_COOLDOWN_SECONDS", "risk", "Event cooldown (s)", "Pause before the same kind of event can fire again.", "float", minimum=0, maximum=600),
    _f("EVENT_DEDUP_GAP_SECONDS", "risk", "Event merge gap (s)", "Observations closer than this are merged into one event.", "float", minimum=0, maximum=120),
    _f("ASSOCIATION_STRATEGY", "risk", "Object-to-student matching", "How detected objects are assigned to students.", "choice", choices=["centroid_distance", "iou", "hybrid"]),
    _f("ASSOCIATION_MAX_DISTANCE_PX", "risk", "Max association distance (px)", "Objects farther than this from a student are not associated.", "float", minimum=10, maximum=2000),
    # ---- tracking ----
    _f("IDENTITY_GRACE_PERIOD_SECONDS", "tracking", "Identity grace period (s)", "How long a lost track may be re-matched to a reappearing person.", "float", minimum=0, maximum=120),
    _f("IDENTITY_MATCH_DISTANCE_RATIO", "tracking", "Identity match distance", "Max reappearance distance as a multiple of the box diagonal.", "float", minimum=0.1, maximum=5),
    _f("IDENTITY_MIN_CONFIRMATION_FRAMES", "tracking", "Frames to confirm a new student", "Consecutive frames needed before a new identity counts as a student.", "int", minimum=1, maximum=30),
    _f("DISPLAY_LABEL_MIN_HOLD_SECONDS", "tracking", "Label hold time (s)", "Cosmetic only: smooths labels on the annotated video.", "float", minimum=0, maximum=10),
    _f("EVIDENCE_CLIP_SECONDS_BEFORE", "tracking", "Evidence clip before (s)", "Seconds of video kept before an event.", "float", minimum=0, maximum=60),
    _f("EVIDENCE_CLIP_SECONDS_AFTER", "tracking", "Evidence clip after (s)", "Seconds of video kept after an event.", "float", minimum=0, maximum=60),
    # ---- storage ----
    _f("MAX_UPLOAD_MB", "storage", "Max upload size (MB)", "Largest video a teacher can upload.", "int", minimum=1, maximum=5000),
    _f("ALLOWED_VIDEO_EXTENSIONS", "storage", "Allowed video types", "Comma-separated, e.g. .mp4,.avi,.mov,.mkv", "str", validator="extensions"),
    _f("VIDEO_RETENTION_DAYS", "storage", "Video retention (days)", "How long uploaded and evidence video is kept.", "int", minimum=1, maximum=3650),
    _f("BIOMETRIC_RETENTION_DAYS", "storage", "Face-data retention (days)", "How long face embeddings are kept.", "int", minimum=1, maximum=3650),
    _f("ALLOW_BIOMETRIC_ENROLLMENT", "storage", "Allow face enrollment", "Turn off to stop registering new student faces.", "bool"),
    _f("UPLOAD_DIR", "storage", "Upload folder", "Where uploaded videos are saved.", "path", restart=True),
    _f("EVIDENCE_DIR", "storage", "Evidence folder", "Where evidence snapshots are saved.", "path", restart=True),
    _f("OUTPUT_VIDEO_DIR", "storage", "Output video folder", "Where annotated videos are saved.", "path", restart=True),
    _f("REPORTS_DIR", "storage", "Reports folder", "Where generated reports are saved.", "path", restart=True),
    # ---- providers ----
    _f("GEMINI_API_KEY", "providers", "Gemini API key", "Primary explanation provider. Stored in .env, never shown again.", "secret", secret=True, optional=True),
    _f("GEMINI_MODEL", "providers", "Gemini model", "Model name, e.g. gemini-2.0-flash.", "str"),
    _f("GROQ_API_KEY", "providers", "Groq API key", "First fallback provider. Stored in .env, never shown again.", "secret", secret=True, optional=True),
    _f("GROQ_MODEL", "providers", "Groq model", "Model name, e.g. llama-3.3-70b-versatile.", "str"),
    _f("LLAMA_BASE_URL", "providers", "Llama / Ollama URL", "Local server address, e.g. http://localhost:11434. Leave empty to disable.", "url", optional=True),
    _f("LLAMA_MODEL", "providers", "Llama model", "Model name served by your Ollama-compatible endpoint.", "str"),
    _f("LLM_TIMEOUT_SECONDS", "providers", "Provider timeout (s)", "How long to wait for a provider before falling back.", "float", minimum=1, maximum=120),
]

FIELD_BY_KEY: dict[str, dict] = {f["key"]: f for f in FIELDS}


# --------------------------------------------------------------------------- #
# .env file handling
# --------------------------------------------------------------------------- #

_LINE_RE = re.compile(r"^\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=(.*)$")


def resolve_env_path(base_dir: Path, cwd: Optional[Path] = None) -> Path:
    """Match pydantic-settings: ``.env`` in the working directory wins, then the project root."""
    cwd = Path(cwd) if cwd else Path.cwd()
    for candidate in (cwd / ".env", Path(base_dir) / ".env"):
        if candidate.exists():
            return candidate
    return Path(base_dir) / ".env"


def _unquote(raw: str) -> str:
    value = raw.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
        inner = value[1:-1]
        if value[0] == '"':
            inner = inner.replace('\\"', '"').replace("\\\\", "\\")
        return inner
    # unquoted: strip a trailing inline comment
    hash_at = value.find(" #")
    if hash_at != -1:
        value = value[:hash_at]
    return value.strip()


def read_env(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    path = Path(path)
    if not path.exists():
        return values
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        match = _LINE_RE.match(line)
        if match:
            values[match.group(1)] = _unquote(match.group(2))
    return values


def format_env_value(value: str) -> str:
    if value == "":
        return ""
    if re.search(r"[\s#\"'$\\]", value):
        return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'
    return value


def write_env(path: Path, updates: Mapping[str, Optional[str]]) -> None:
    """Apply ``updates`` (``None`` deletes the key) while keeping every other line as-is."""
    path = Path(path)
    raw_bytes = path.read_bytes() if path.exists() else b""
    existing = raw_bytes.decode("utf-8-sig")  # bytes, so CRLF survives (read_text would translate it)
    newline = "\r\n" if "\r\n" in existing else "\n"
    lines = existing.splitlines()
    remaining = dict(updates)
    out: list[str] = []
    for line in lines:
        match = _LINE_RE.match(line) if not line.lstrip().startswith("#") else None
        if match and match.group(1) in remaining:
            key = match.group(1)
            new_value = remaining.pop(key)
            if new_value is None:
                continue  # delete the line
            out.append(f"{key}={format_env_value(new_value)}")
        else:
            out.append(line)
    additions = [(k, v) for k, v in remaining.items() if v is not None]
    if additions:
        if out and out[-1].strip():
            out.append("")
        out.append("# Added via the EduGuard Developer Console")
        out.extend(f"{k}={format_env_value(v)}" for k, v in additions)
    if not existing and not out:
        return
    text = newline.join(out) + newline

    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        backup = path.with_name(path.name + ".bak")
        backup.write_bytes(raw_bytes)
        _restrict(backup)
    fd, tmp_name = tempfile.mkstemp(prefix=".env.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            handle.write(text)
        _restrict(Path(tmp_name))
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)


def _restrict(path: Path) -> None:
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass  # best effort (not supported on some Windows setups)


# --------------------------------------------------------------------------- #
# Validation
# --------------------------------------------------------------------------- #

_TRUE = {"true", "1", "yes", "on"}
_FALSE = {"false", "0", "no", "off"}


def to_env_string(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        text = repr(value)
        return text[:-2] if text.endswith(".0") else text
    return str(value)


def coerce(field: Mapping[str, Any], raw: Any) -> tuple[Any, Optional[str]]:
    """Return ``(typed_value, error)``. ``error`` is a short human sentence or ``None``."""
    ftype = field["type"]
    if isinstance(raw, str):
        raw = raw.strip()
    if raw is None or raw == "":
        if field.get("optional"):
            return ("" if ftype in ("secret", "url", "str") else None), None
        return None, "A value is required."
    if isinstance(raw, str) and (len(raw) > MAX_VALUE_LENGTH or re.search(r"[\r\n\x00]", raw)):
        return None, f"Must be a single line of at most {MAX_VALUE_LENGTH} characters."

    if ftype == "bool":
        if isinstance(raw, bool):
            return raw, None
        text = str(raw).lower()
        if text in _TRUE:
            return True, None
        if text in _FALSE:
            return False, None
        return None, "Must be true or false."
    if ftype in ("int", "float"):
        try:
            if isinstance(raw, bool):
                raise ValueError
            number = int(str(raw)) if ftype == "int" else float(str(raw))
        except ValueError:
            return None, "Must be a whole number." if ftype == "int" else "Must be a number."
        if field.get("min") is not None and number < field["min"]:
            return None, f"Must be at least {to_env_string(field['min'])}."
        if field.get("max") is not None and number > field["max"]:
            return None, f"Must be at most {to_env_string(field['max'])}."
        return number, None
    if ftype == "choice":
        text = str(raw).lower()
        if text not in field["choices"]:
            return None, "Must be one of: " + ", ".join(field["choices"]) + "."
        return text, None
    if ftype == "url":
        text = str(raw)
        if not re.fullmatch(r"https?://[^\s/$.?#][^\s]*", text):
            return None, "Must start with http:// or https:// and contain no spaces."
        return text.rstrip("/"), None
    if ftype == "secret":
        text = str(raw)
        if re.search(r"\s", text):
            return None, "Must not contain spaces."
        if field.get("min") and len(text) < field["min"]:
            return None, f"Must be at least {int(field['min'])} characters."
        return text, None
    if ftype == "path":
        text = str(raw)
        if re.search(r"[<>|?*]", text):
            return None, "Contains characters that are not valid in a path."
        return text, None

    # plain string, optionally validated
    text = str(raw)
    validator = field.get("validator")
    if validator == "cors":
        items = [p.strip() for p in text.split(",") if p.strip()]
        if not items:
            return None, "Provide at least one origin."
        for item in items:
            if item != "*" and not re.fullmatch(r"https?://[^\s/]+", item):
                return None, f"'{item}' is not a valid origin (use http://host:port, no path)."
        return ",".join(items), None
    if validator == "extensions":
        items = [p.strip().lower() for p in text.split(",") if p.strip()]
        if not items:
            return None, "Provide at least one extension."
        for item in items:
            if not re.fullmatch(r"\.[a-z0-9]{1,6}", item):
                return None, f"'{item}' is not a valid extension (example: .mp4)."
        return ",".join(items), None
    return text, None


def validate_updates(current: Mapping[str, Any], updates: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, str]]:
    """Validate a set of ``{KEY: raw}`` updates. Returns ``(typed_values, errors)``."""
    typed: dict[str, Any] = {}
    errors: dict[str, str] = {}
    for key, raw in updates.items():
        field = FIELD_BY_KEY.get(key)
        if field is None:
            errors[key] = "This setting cannot be changed from the console."
            continue
        value, error = coerce(field, raw)
        if error:
            errors[key] = error
        else:
            typed[key] = value

    # Cross-field rule: medium < high < critical.
    merged = {**{k: current.get(k) for k in ("RISK_THRESHOLD_MEDIUM", "RISK_THRESHOLD_HIGH", "RISK_THRESHOLD_CRITICAL")}, **typed}
    if any(k in typed for k in ("RISK_THRESHOLD_MEDIUM", "RISK_THRESHOLD_HIGH", "RISK_THRESHOLD_CRITICAL")):
        try:
            med, high, crit = (float(merged[k]) for k in ("RISK_THRESHOLD_MEDIUM", "RISK_THRESHOLD_HIGH", "RISK_THRESHOLD_CRITICAL"))
            if not (med < high < crit):
                for k in ("RISK_THRESHOLD_MEDIUM", "RISK_THRESHOLD_HIGH", "RISK_THRESHOLD_CRITICAL"):
                    if k in typed:
                        errors.setdefault(k, "Thresholds must satisfy medium < high < critical.")
        except (TypeError, ValueError):
            pass
    return typed, errors


# --------------------------------------------------------------------------- #
# Reading and applying settings against a live settings object
# --------------------------------------------------------------------------- #

def mask_secret(value: Optional[str]) -> str:
    if not value:
        return ""
    tail = value[-4:] if len(value) >= 12 else ""
    return SECRET_PLACEHOLDER + tail


def describe(settings_obj: Any, env_path: Path, defaults: Mapping[str, Any],
             environ: Optional[Mapping[str, str]] = None) -> list[dict]:
    """Return the editable settings grouped for the UI. Secrets are masked, never returned."""
    environ = os.environ if environ is None else environ
    file_values = read_env(env_path)
    groups = []
    for group in GROUPS:
        items = []
        for field in (f for f in FIELDS if f["group"] == group["id"]):
            live = getattr(settings_obj, field["attr"], None)
            key = field["key"]
            source = "env_file" if key in file_values else ("environment" if key in environ else "default")
            item = {
                "key": key, "label": field["label"], "help": field["help"], "type": field["type"],
                "choices": field["choices"], "min": field["min"], "max": field["max"],
                "restart": field["restart"], "secret": field["secret"], "danger": field["danger"],
                "optional": field["optional"], "source": source,
                "default": None if field["secret"] else defaults.get(field["attr"]),
            }
            if field["secret"]:
                item["configured"] = bool(live)
                item["preview"] = mask_secret(live) if live else ""
                item["value"] = None
                item["is_default_secret"] = bool(live) and live == defaults.get(field["attr"])
            else:
                item["value"] = live
            # A restart-only value saved to .env but not yet running.
            pending = False
            if field["restart"] and key in file_values and not field["secret"]:
                typed, err = coerce(field, file_values[key])
                pending = err is None and typed != live
            item["pending_restart"] = pending
            items.append(item)
        groups.append({**group, "items": items})
    return groups


def current_values(settings_obj: Any) -> dict[str, Any]:
    return {f["key"]: getattr(settings_obj, f["attr"], None) for f in FIELDS}


def apply_updates(settings_obj: Any, env_path: Path, updates: Mapping[str, Any],
                  clears: Iterable[str] = ()) -> dict:
    """Validate, persist to ``.env`` and apply live where possible.

    ``updates`` holds new values. For secrets an empty/missing value means "leave
    unchanged"; to remove a secret list its key in ``clears``.
    Returns ``{"ok": bool, "errors": {...}, "changed": [...], "applied_live": [...], "restart_required": [...]}``.
    """
    clears = [c for c in clears if c in FIELD_BY_KEY]
    cleaned: dict[str, Any] = {}
    for key, raw in updates.items():
        field = FIELD_BY_KEY.get(key)
        if field and field["secret"] and (raw is None or (isinstance(raw, str) and raw.strip() == "")):
            continue  # untouched secret
        cleaned[key] = raw

    typed, errors = validate_updates(current_values(settings_obj), cleaned)
    for key in clears:
        if not FIELD_BY_KEY[key]["optional"]:
            errors[key] = "This setting is required and cannot be cleared."
    if errors:
        return {"ok": False, "errors": errors, "changed": [], "applied_live": [], "restart_required": []}

    file_updates: dict[str, Optional[str]] = {k: to_env_string(v) for k, v in typed.items()}
    for key in clears:
        file_updates[key] = None
        typed[key] = None if FIELD_BY_KEY[key]["type"] in ("secret", "url") else ""

    # Skip no-ops so the audit trail and .env stay clean.
    live_values = current_values(settings_obj)
    file_values = read_env(env_path)
    changed: list[str] = []
    for key, value in list(file_updates.items()):
        field = FIELD_BY_KEY[key]
        if value is None:
            if key in file_values or live_values.get(key):
                changed.append(key)
            else:
                file_updates.pop(key)
                typed.pop(key, None)
        elif file_values.get(key) == value and live_values.get(key) == typed[key]:
            file_updates.pop(key)
            typed.pop(key, None)
        else:
            changed.append(key)

    if file_updates:
        write_env(env_path, file_updates)

    applied, restart = [], []
    for key in changed:
        field = FIELD_BY_KEY[key]
        if field["restart"]:
            restart.append(key)
            continue
        value = typed.get(key)
        if value in (None, "") and field["type"] in ("secret", "url"):
            value = None
        try:
            setattr(settings_obj, field["attr"], value)
            applied.append(key)
        except Exception:  # noqa: BLE001 - a frozen/odd settings object: needs a restart instead
            restart.append(key)
    return {"ok": True, "errors": {}, "changed": changed, "applied_live": applied, "restart_required": restart}


def reset_key(settings_obj: Any, env_path: Path, key: str, defaults: Mapping[str, Any]) -> dict:
    """Remove ``key`` from ``.env`` so the built-in default applies again."""
    field = FIELD_BY_KEY.get(key)
    if field is None:
        return {"ok": False, "errors": {key: "This setting cannot be changed from the console."}, "changed": [], "applied_live": [], "restart_required": []}
    in_file = key in read_env(env_path)
    if in_file:
        write_env(env_path, {key: None})
    if field["restart"]:
        return {"ok": True, "errors": {}, "changed": [key] if in_file else [], "applied_live": [], "restart_required": [key] if in_file else []}
    try:
        setattr(settings_obj, field["attr"], defaults.get(field["attr"]))
        applied = [key]
    except Exception:  # noqa: BLE001
        applied = []
    return {"ok": True, "errors": {}, "changed": [key] if in_file else [], "applied_live": applied, "restart_required": []}
