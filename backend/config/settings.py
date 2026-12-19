"""
Centralized configuration for EduGuard AI.

CRITICAL: Every numeric threshold in this file is PROVISIONAL / engineering
default unless explicitly marked VERIFIED. None of the thresholds below have
been scientifically validated against ground-truth data. They exist to make
the system runnable and are meant to be tuned later via .env or
config/thresholds.yaml WITHOUT touching code.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

try:
    from pydantic_settings import BaseSettings
    from pydantic import Field
except ImportError:  # pydantic v1 fallback
    from pydantic import BaseSettings, Field  # type: ignore

BASE_DIR = Path(__file__).resolve().parent.parent.parent

ANALYSIS_PROFILE_PRESETS = {
    "fast_cpu": {"pose_interval": 3, "object_detection_interval": 8, "inference_max_dimension": 416},
    "balanced_cpu": {"pose_interval": 2, "object_detection_interval": 5, "inference_max_dimension": 640},
    "high_accuracy": {"pose_interval": 1, "object_detection_interval": 1, "inference_max_dimension": 768},
}


class Settings(BaseSettings):
    # ---- App ----
    app_name: str = "EduGuard AI"
    environment: str = Field(default="development")  # development|testing|production
    debug: bool = True
    base_dir: Path = BASE_DIR

    # ---- Model paths (PROPOSED default locations; must exist on disk to load) ----
    eduguard_od_model: str = Field(default="./models/EduGuard-OD-v1.pt")
    eduguard_cba_model: str = Field(default="./models/EduGuard-CBA-v1.pt")
    eduguard_pose_model: str = Field(default="./models/yolo11m-pose.pt")
    fast_cpu_pose_model: str = Field(default="./models/yolo11n-pose.pt")
    fast_cpu_od_model: str = Field(default="./models/EduGuard-OD-v1.pt")
    phone_fallback_model: str = Field(default="./models/yolo11n.pt")
    inference_device: str = Field(default="cpu")  # cpu|cuda
    # CPU threads PyTorch/OpenCV may use. 0 = automatic (all cores except two, so the browser and the
    # operating system stay responsive while the models run on the same computer).
    inference_threads: int = Field(default=0)
    # Live camera on CPU: use the light (nano) pose model instead of the medium one. The medium model needs
    # about a second per frame on a laptop, and head-turn detection counts frames, so it never confirmed in time.
    live_fast_pose_on_cpu: bool = Field(default=True)
    # Lets a person create a developer account from the sign-up page. Empty = disabled (except for the very
    # first developer on a fresh install). Set it in the Developer Console > Settings.
    developer_signup_code: str = Field(default="")

    # ---- CPU Performance & Model Scheduling Settings ----
    inference_max_dimension: int = Field(default=768, description="Max dimension for inference-only frame scaling")
    pose_interval: int = Field(default=2, description="Run pose model every N frames (default 2)")
    object_detection_interval: int = Field(default=5, description="Run OD model every N frames (default 5)")
    tracker_update_interval: int = Field(default=1, description="Update tracking every N frames (default 1)")
    behavior_update_rate: float = Field(default=10.0, description="Target behavior update frequency in Hz")
    analysis_profile: str = Field(default="balanced_cpu", description="Analysis profile: fast_cpu | balanced_cpu | high_accuracy")
    enable_half_precision: bool = Field(default=False, description="Enable FP16 half-precision (auto-False on CPU)")
    enable_gpu_acceleration: bool = Field(default=False, description="Enable GPU acceleration if available")
    db_batch_size: int = Field(default=100, description="Batch size for state snapshot DB persistence")

    # ---- Inference scheduling (PROPOSED, configurable per §62) ----
    inference_stride: int = Field(default=1, description="1=every frame, 2=every 2nd frame, ...")

    # ---- Association (PROPOSED — NOT validated, see spec §12) ----
    association_max_distance_px: float = Field(default=250.0)
    association_strategy: str = Field(default="centroid_distance")  # centroid_distance|iou|hybrid

    # ---- Temporal engine (PROPOSED, must remain configurable per §19) ----
    temporal_buffer_seconds: float = Field(default=30.0)
    temporal_min_persistence_seconds: float = Field(
        default=6.0, description="Minimum sustained duration before a behavior pattern is eligible to raise risk"
    )
    temporal_min_occurrences: int = Field(
        default=3, description="Minimum repeated occurrences within the buffer window before escalation"
    )
    risk_decay_half_life_seconds: float = Field(
        default=15.0, description="PROPOSED gradual decay model (exponential); not scientifically validated"
    )

    # ---- Event engine ----
    event_cooldown_seconds: float = Field(default=20.0)
    event_dedup_gap_seconds: float = Field(
        default=5.0, description="Observations within this gap are merged into one event"
    )

    # ---- Track identity stitching (backend/inference/identity_resolver.py) ----
    # PROVISIONAL, like the thresholds below — ByteTrack itself has no
    # ground-truth ID-switch benchmark run against this classroom footage
    # yet (see backend/inference/tracking.py's own docstring caveat), so
    # these were chosen to be conservative (favor a missed re-identification
    # over a false merge of two different students) rather than tuned.
    identity_grace_period_seconds: float = Field(
        default=20.0, description="How long a lost track stays eligible to be re-matched to a reappearing person"
    )
    identity_match_distance_ratio: float = Field(
        default=0.8, description="Max allowed reappearance distance, as a multiple of the lost track's own bbox diagonal"
    )
    identity_min_confirmation_frames: int = Field(
        default=3,
        description=(
            "A brand-new stable identity (one that didn't re-match a recently-lost one) must be observed "
            "this many CONSECUTIVE frames before it is treated as a real student — i.e. before a Track row "
            "is created and it becomes visible in the Student Table / Alerts / Reports / session student "
            "count. Fixes: a single spurious/duplicate ByteTrack detection (a ghost box, a brief double-"
            "detection during fast motion) instantly registering as a permanent phantom student. This is a "
            "separate lever from the grace-period/distance settings above — those govern RE-matching an "
            "already-confirmed identity across a gap; this one governs whether a NEW identity should be "
            "trusted at all in the first place."
        ),
    )
    identity_min_confirmation_seconds: float = Field(
        default=1.5,
        description="A new identity must also be seen for this many seconds of video time before it counts as a student (stops ghost boxes becoming extra students).",
    )
    display_label_min_hold_seconds: float = Field(
        default=1.5,
        description=(
            "PURELY COSMETIC — see backend/services/frame_annotation.py::DisplayLabelSmoother. Does not "
            "affect evidence.stable_label, risk scoring, events, or anything persisted; only smooths what "
            "text/color is drawn on the annotated output video/live preview, so a properly-debounced label "
            "change doesn't look like flicker to someone watching the video at normal speed. PROVISIONAL, "
            "like the identity settings above — chosen to feel smooth without noticeably lagging a real "
            "behavior change, not validated against real footage yet."
        ),
    )

    # ---- Risk thresholds (PROPOSED, 0-1 scale) ----
    risk_threshold_medium: float = Field(default=0.35)
    risk_threshold_high: float = Field(default=0.60)
    risk_threshold_critical: float = Field(default=0.85)

    # ---- Evidence clips (PROPOSED) ----
    evidence_clip_seconds_before: float = Field(default=5.0)
    evidence_clip_seconds_after: float = Field(default=5.0)

    # ---- Database ----
    database_url: str = Field(default=f"sqlite:///{(BASE_DIR / 'data' / 'eduguard.db').as_posix()}")

    # ---- Auth ----
    secret_key: str = Field(default="CHANGE_ME_DEV_ONLY_NOT_FOR_PRODUCTION")
    access_token_expire_minutes: int = Field(default=480)

    cors_origins: str = Field(
        default="http://localhost:3000,http://127.0.0.1:3000,http://localhost:5500,http://127.0.0.1:5500,http://localhost:8000,http://127.0.0.1:8000,http://localhost:5173,http://127.0.0.1:5173,http://localhost:8080,http://127.0.0.1:8080"
    )

    # ---- LLM providers (LOCKED order: Gemini -> Groq -> Llama, spec §48) ----
    gemini_api_key: Optional[str] = Field(default=None)
    gemini_model: str = Field(default="gemini-2.0-flash")
    groq_api_key: Optional[str] = Field(default=None)
    groq_model: str = Field(default="llama-3.3-70b-versatile")
    llama_base_url: Optional[str] = Field(
        default=None, description="e.g. http://localhost:11434 for a local Ollama server"
    )
    llama_model: str = Field(default="llama3.1")
    llm_timeout_seconds: float = Field(default=15.0)

    pose_behavior: dict = Field(default_factory=dict)
    extended_behavior: dict = Field(default_factory=dict)

    # ---- Pose-primary path (spec: Pose is PRIMARY, CBA supplementary) ----
    # Documented working baseline used person_confidence=0.45. Real-video
    # testing on an actual classroom (848x478, back-row students) showed
    # lowering this recovers back-row detections that 0.45 (and ultralytics'
    # own ~0.25 default) miss. Chosen WITHOUT further per-value testing per
    # explicit instruction — 0.15 is a deliberate middle ground: clearly
    # lower than both prior values to materially help small/distant-person
    # recall, while not going so low (e.g. 0.05) that noise detections
    # start flooding the tracker. Still PROPOSED/configurable, not
    # re-derived from a grid search.
    pose_primary_person_confidence: float = Field(default=0.15)

    # ---- Uploads ----
    upload_dir: str = Field(default="./data/uploads")
    evidence_dir: str = Field(default="./data/evidence")
    output_video_dir: str = Field(
        default="./data/output_videos",
        description="Where the complete annotated output video is written for each uploaded-video session",
    )
    reports_dir: str = Field(default="./data/reports")
    max_upload_mb: int = Field(default=500)
    allowed_video_extensions: str = Field(default=".mp4,.avi,.mov,.mkv")
    video_retention_days: int = Field(default=30, description="Automatic retention window for uploaded and evidence video files")
    biometric_retention_days: int = Field(default=365, description="Retention window for enrolled face embeddings")
    allow_biometric_enrollment: bool = Field(default=True)

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = False


settings = Settings()
