"""
EduGuard-CBA-v1 wrapper. Classifies a PERSON CROP produced from a
YOLO11-Pose bounding box (spec §12 "Explicit integration point"). Confirmed
against real weights: exactly 7 classes matching BehaviorLabel.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from backend.inference.schemas import BehaviorLabel

LOCKED_CLASS_ORDER = [
    "Looking_Forward", "Raising_Hand", "Reading", "Sleeping",
    "Standing", "Turning_Around", "Writing",
]


@dataclass
class BehaviorPrediction:
    label: BehaviorLabel
    confidence: float


class BehaviorClassifier:
    def __init__(self, model, image_size: int = 224):
        self.model = model
        self.image_size = image_size

    def classify_crop(self, crop, device: str = "cpu") -> Optional[BehaviorPrediction]:
        """`crop` is a PIL Image (or compatible) of a single person, already
        cropped from a Pose bounding box. Returns None if CBA produces no
        usable probability distribution — callers must treat that as
        BehaviorLabel.UNKNOWN, never fabricate a label."""
        results = self.model.predict(
            source=crop, imgsz=self.image_size, verbose=False, device=device,
        )
        if not results:
            return None
        probs = getattr(results[0], "probs", None)
        if probs is None:
            return None
        names = results[0].names if hasattr(results[0], "names") else dict(enumerate(LOCKED_CLASS_ORDER))
        top1 = int(probs.top1)
        confidence = float(probs.top1conf)
        label_str = names.get(top1, None)
        try:
            label = BehaviorLabel(label_str)
        except ValueError:
            return None  # unrecognized class name — do not guess
        return BehaviorPrediction(label=label, confidence=confidence)
