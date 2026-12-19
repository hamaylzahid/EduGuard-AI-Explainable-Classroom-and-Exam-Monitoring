"""
Pose wrapper — YOLO11-Pose is the ONLY authoritative person detector
(spec §3-4). Never use EduGuard-OD-v1 for person detection.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

from backend.inference.schemas import BoundingBox


@dataclass
class PersonDetection:
    bbox: BoundingBox
    confidence: float
    keypoints_xy: Optional[List[tuple[float, float]]] = None
    keypoints_confidence: Optional[List[float]] = None


class PoseDetector:
    """Thin wrapper around an ultralytics YOLO11-Pose model.

    The `model` is injected so this class is unit-testable with a fake
    object that mimics the ultralytics results shape, without requiring
    real weights or the ultralytics package at test time.
    """

    def __init__(self, model):
        self.model = model  # an ultralytics.YOLO instance (or compatible fake)

    def detect(self, frame, device: str = "cpu") -> List[PersonDetection]:
        results = self.model.predict(source=frame, verbose=False, device=device)
        detections: List[PersonDetection] = []
        for result in results:
            boxes = getattr(result, "boxes", None)
            keypoints = getattr(result, "keypoints", None)
            if boxes is None:
                continue
            xyxy = boxes.xyxy.detach().cpu().tolist()
            confs = boxes.conf.detach().cpu().tolist()
            for i, bbox in enumerate(xyxy):
                kp_xy = None
                kp_conf = None
                if keypoints is not None:
                    try:
                        kp_xy = [tuple(p) for p in keypoints.xy[i].detach().cpu().tolist()]
                        kp_conf = keypoints.conf[i].detach().cpu().tolist() if keypoints.conf is not None else None
                    except Exception:
                        kp_xy, kp_conf = None, None
                detections.append(PersonDetection(
                    bbox=BoundingBox(x1=bbox[0], y1=bbox[1], x2=bbox[2], y2=bbox[3]),
                    confidence=float(confs[i]),
                    keypoints_xy=kp_xy,
                    keypoints_confidence=kp_conf,
                ))
        return detections
