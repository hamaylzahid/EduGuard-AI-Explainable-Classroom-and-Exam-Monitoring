"""
EduGuard-OD-v1 wrapper. Runs on the FULL FRAME only. NEVER call this on a
person crop expecting a person label — OD has no person/student/teacher
class (confirmed by real-weight verification: od_person_labels_present=false).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

from backend.inference.schemas import BoundingBox

# The locked 20-class taxonomy, confirmed against real weights.
KNOWN_OD_CLASSES = {
    "mobile_phone", "book", "calculator", "laptop", "bag", "pencil",
    "charging_cable", "earphones", "glasses", "keyboard", "lecture_notes",
    "markers", "mouse", "pc", "pen", "screen", "student_id_card", "wallet",
    "watch", "water_bottle",
}


# Synonyms mapping to canonical 20-class taxonomy.
OD_CLASS_SYNONYMS = {
    "cell phone": "mobile_phone",
    "cell_phone": "mobile_phone",
    "cellphone": "mobile_phone",
    "phone": "mobile_phone",
    "mobile phone": "mobile_phone",
    "mobile_phone": "mobile_phone",
    "smartphone": "mobile_phone",
    "telephone": "mobile_phone",
    "laptop": "laptop",
    "notebook": "laptop",
    "computer": "laptop",
    "earphones": "earphones",
    "earphone": "earphones",
    "headphones": "earphones",
    "headphone": "earphones",
    "airpods": "earphones",
    "lecture_notes": "lecture_notes",
    "lecture_note": "lecture_notes",
    "notes": "lecture_notes",
    "note": "lecture_notes",
    "water_bottle": "water_bottle",
    "waterbottle": "water_bottle",
    "bottle": "water_bottle",
    "student_id_card": "student_id_card",
    "id_card": "student_id_card",
    "id card": "student_id_card",
    "idcard": "student_id_card",
    "charging_cable": "charging_cable",
    "charging cable": "charging_cable",
    "cable": "charging_cable",
    "charger": "charging_cable",
}


def normalize_object_class(raw_name: str) -> str:
    """Normalize raw object detection class names to canonical taxonomy."""
    cleaned = str(raw_name).strip().lower()
    if cleaned in OD_CLASS_SYNONYMS:
        return OD_CLASS_SYNONYMS[cleaned]
    underscored = cleaned.replace(" ", "_").replace("-", "_")
    if underscored in OD_CLASS_SYNONYMS:
        return OD_CLASS_SYNONYMS[underscored]
    if underscored in KNOWN_OD_CLASSES:
        return underscored
    return raw_name


# ---------------------------------------------------------------------------
# Phone detection constants — detection-layer only, no rule/threshold changes
# ---------------------------------------------------------------------------
# OD model gets its own higher inference resolution so small phones are not
# shrunk to noise pixels. Pose still uses inference_max_dimension (768) for
# speed. We pass imgsz directly to YOLO predict() so YOLO's own letter-box
# pipeline handles the resize and returns coordinates in original-frame space.
_OD_IMGSZ = 768

# Aspect-ratio guard: a bbox labelled "laptop" that is taller than it is wide
# is almost certainly a phone held in portrait orientation.
# Codex confirmed the OD model mislabels the phone as "laptop" at larger
# imgsz — this guard corrects it without retraining or changing any rule.
_PHONE_PORTRAIT_RATIO = 1.05   # height / width > this → reclassify laptop → mobile_phone

# Ignore detections smaller than this in either dimension (noise filter).
_PHONE_MIN_PX = 8


@dataclass
class ObjectDetection:
    object_class: str
    confidence: float
    bbox: BoundingBox


class ObjectDetector:
    def __init__(self, model, confidence_threshold: float = 0.25, phone_model=None,
                 phone_confidence_threshold: float = 0.20):
        self.model = model
        self.confidence_threshold = confidence_threshold
        self.phone_model = phone_model
        self.phone_confidence_threshold = phone_confidence_threshold
        self.imgsz = _OD_IMGSZ  # live camera lowers this for speed; video keeps the default
        self.full_resolution = False  # uploaded video: look at the original frame, not one shrunk for the pose model

    def detect(
        self,
        frame,
        device: str = "cpu",
        max_dimension: Optional[int] = None,  # kept for API compat; OD uses _OD_IMGSZ instead
        half: bool = False,
    ) -> List[ObjectDetection]:
        orig_h, orig_w = frame.shape[:2]
        infer_source = frame
        scale_x = scale_y = 1.0
        if self.full_resolution:
            max_dimension = None   # shrinking first turned a phone into a few pixels the detector could not see
        if max_dimension is not None and max(orig_h, orig_w) > max_dimension > 0:
            scale = max_dimension / max(orig_h, orig_w)
            new_w, new_h = max(32, int(orig_w * scale)), max(32, int(orig_h * scale))
            import cv2
            infer_source = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)
            scale_x, scale_y = orig_w / new_w, orig_h / new_h

        # OD uses its own fixed imgsz passed directly into YOLO predict() so
        # YOLO's letter-boxing pipeline handles the resize internally.
        # This gives the model 1280px resolution (instead of the pose
        # pipeline's 768px cap), making small phones visible rather than
        # sub-5px noise.  The original frame is never modified and is written
        # to the output video unchanged.
        use_half = half and str(device).lower() not in ("cpu", "")

        predict_kwargs = dict(
            source=infer_source,
            conf=self.confidence_threshold,
            verbose=False,
            device=device,
            imgsz=self.imgsz,   # phone-safe resolution; pose keeps its own 768-cap for speed
        )
        if use_half:
            predict_kwargs["half"] = True

        results = self.model.predict(**predict_kwargs)
        detections: List[ObjectDetection] = []
        for result in results:
            boxes = getattr(result, "boxes", None)
            if boxes is None:
                continue
            names = result.names if hasattr(result, "names") else {}
            xyxy = boxes.xyxy.detach().cpu().tolist()
            confs = boxes.conf.detach().cpu().tolist()
            cls_ids = boxes.cls.detach().cpu().tolist()
            for i, bbox in enumerate(xyxy):
                raw_label = names.get(int(cls_ids[i]), str(int(cls_ids[i])))
                canonical_label = normalize_object_class(raw_label)

                # Coordinates are already in original-frame space because
                # YOLO's own letter-box pipeline rescales them internally
                # when imgsz is passed via predict().
                bx1 = max(0.0, min(float(orig_w), float(bbox[0]) * scale_x))
                by1 = max(0.0, min(float(orig_h), float(bbox[1]) * scale_y))
                bx2 = max(0.0, min(float(orig_w), float(bbox[2]) * scale_x))
                by2 = max(0.0, min(float(orig_h), float(bbox[3]) * scale_y))

                box_w = bx2 - bx1
                box_h = by2 - by1

                # Skip noise-level boxes (too small to be a real object)
                if box_w < _PHONE_MIN_PX or box_h < _PHONE_MIN_PX:
                    continue

                # Aspect-ratio guard: portrait bbox mislabelled as laptop →
                # reclassify to mobile_phone (Codex-confirmed failure mode).
                # Real laptops are always landscape (width >> height); a phone
                # held upright is portrait (height > width).
                # Detection-layer only — no threshold or rule changes.
                if canonical_label == "laptop" and box_h > box_w * _PHONE_PORTRAIT_RATIO:
                    canonical_label = "mobile_phone"

                if bx2 > bx1 and by2 > by1:
                    detections.append(ObjectDetection(
                        object_class=canonical_label,
                        confidence=float(confs[i]),
                        bbox=BoundingBox(
                            x1=bx1,
                            y1=by1,
                            x2=bx2,
                            y2=by2,
                        ),
                    ))
        if self.phone_model is not None:
            phone_kwargs = {"source": infer_source, "conf": self.phone_confidence_threshold,
                            "classes": [67], "imgsz": self.imgsz,
                            "verbose": False, "device": device}
            if use_half:
                phone_kwargs["half"] = True
            try:
                for result in self.phone_model.predict(**phone_kwargs):
                    boxes = getattr(result, "boxes", None)
                    if boxes is None:
                        continue
                    for bbox, confidence in zip(boxes.xyxy.detach().cpu().tolist(),
                                                boxes.conf.detach().cpu().tolist()):
                        bx1, by1, bx2, by2 = [float(v) for v in bbox]
                        bx1, bx2 = bx1 * scale_x, bx2 * scale_x
                        by1, by2 = by1 * scale_y, by2 * scale_y
                        bx1, by1 = max(0.0, min(orig_w, bx1)), max(0.0, min(orig_h, by1))
                        bx2, by2 = max(0.0, min(orig_w, bx2)), max(0.0, min(orig_h, by2))
                        if bx2 - bx1 < _PHONE_MIN_PX or by2 - by1 < _PHONE_MIN_PX:
                            continue
                        duplicate = any(o.object_class == "mobile_phone" and
                            max(0.0, min(o.bbox.x2, bx2)-max(o.bbox.x1, bx1)) *
                            max(0.0, min(o.bbox.y2, by2)-max(o.bbox.y1, by1)) > 0
                            for o in detections)
                        if not duplicate:
                            detections.append(ObjectDetection("mobile_phone", float(confidence),
                                BoundingBox(x1=bx1, y1=by1, x2=bx2, y2=by2)))
            except Exception:
                pass
        return detections
