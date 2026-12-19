"""
Builds a real InferencePipeline from the paths in settings. Raises a clear,
specific error if a weight file is missing rather than silently falling
back to a fake model — per spec §9, never substitute fake models.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from backend.config.settings import settings
from backend.inference.behavior import BehaviorClassifier
from backend.inference.object_detection import ObjectDetector
from backend.inference.pipeline import InferencePipeline
from backend.inference.tracking import PersonTracker


class ModelNotAvailableError(RuntimeError):
    pass


def _require_weight(path_str: str, label: str) -> Path:
    p = Path(path_str)
    if not p.exists():
        raise ModelNotAvailableError(
            f"{label} weights not found at {p}. Place the real .pt file there "
            f"or update the corresponding path in .env. See models/README.md."
        )
    return p


def build_inference_pipeline() -> InferencePipeline:
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise ModelNotAvailableError(
            "ultralytics is not installed. Run: pip install -r requirements.txt"
        ) from exc

    pose_path = _require_weight(settings.eduguard_pose_model, "YOLO11-Pose")
    cba_path = _require_weight(settings.eduguard_cba_model, "EduGuard-CBA-v1")
    od_path = _require_weight(settings.eduguard_od_model, "EduGuard-OD-v1")

    pose_model = YOLO(str(pose_path))
    cba_model = YOLO(str(cba_path))
    od_model = YOLO(str(od_path))

    return InferencePipeline(
        tracker=PersonTracker(pose_model),
        behavior_classifier=BehaviorClassifier(cba_model),
        object_detector=ObjectDetector(od_model),
        association_max_distance_px=settings.association_max_distance_px,
        device=settings.inference_device,
    )


import logging

logger = logging.getLogger("eduguard.services.model_loader")


def build_pose_primary_components(
    with_cba: bool = False,
    with_od: bool = False,
    person_confidence: Optional[float] = None,
    profile: Optional[str] = None,
    pose_profile: Optional[str] = None,
):
    """Loads what the Pose-primary path needs: YOLO11-Pose (+ByteTrack)
    always, EduGuard-CBA-v1 only if with_cba=True (supplementary evidence),
    EduGuard-OD-v1 only if with_od=True (object evidence for EXAM_MODE risk
    scoring, spec-required for the production pipeline).

    Supports analysis profiles:
      - 'fast_cpu': uses lightweight pose model if present, safely falls back
      - 'balanced_cpu': standard pose model with scheduled intervals
      - 'high_accuracy': standard pose model on full resolution
    """
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise ModelNotAvailableError(
            "ultralytics is not installed. Run: pip install -r requirements.txt"
        ) from exc

    resolved_profile = profile or settings.analysis_profile
    resolved_confidence = person_confidence if person_confidence is not None else settings.pose_primary_person_confidence

    pose_model_path = Path(settings.eduguard_pose_model)
    # pose_profile lets the caller pick a lighter POSE model without also changing the object detector.
    if (pose_profile or resolved_profile) == "fast_cpu":
        fast_path = Path(settings.fast_cpu_pose_model)
        if fast_path.exists():
            logger.info("Using fast_cpu pose model: %s", fast_path)
            pose_model_path = fast_path
        else:
            logger.info(
                "fast_cpu pose model not found at %s; safely falling back to standard %s",
                fast_path,
                pose_model_path,
            )

    if not pose_model_path.exists():
        _require_weight(str(pose_model_path), "YOLO11-Pose")

    pose_model = YOLO(str(pose_model_path))
    tracker = PersonTracker(pose_model, person_confidence=resolved_confidence)

    classifier = None
    if with_cba:
        cba_path = _require_weight(settings.eduguard_cba_model, "EduGuard-CBA-v1")
        cba_model = YOLO(str(cba_path))
        classifier = BehaviorClassifier(cba_model)

    object_detector = None
    if with_od:
        od_model_path = Path(settings.eduguard_od_model)
        if resolved_profile == "fast_cpu":
            fast_od = Path(settings.fast_cpu_od_model)
            if fast_od.exists():
                od_model_path = fast_od

        if not od_model_path.exists():
            _require_weight(str(od_model_path), "EduGuard-OD-v1")

        od_model = YOLO(str(od_model_path))
        phone_path = Path(settings.phone_fallback_model)
        phone_model = YOLO(str(phone_path)) if phone_path.exists() else None
        object_detector = ObjectDetector(od_model, phone_model=phone_model)

    return tracker, classifier, object_detector
