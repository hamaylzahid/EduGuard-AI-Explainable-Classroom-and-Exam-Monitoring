"""
ByteTrack wrapper. Ultralytics exposes ByteTrack via `model.track(...)`
rather than a separate library call — this wrapper uses that path so the
locked component (ByteTrack) is actually what's running, not a
reimplementation.

NOTE: identity-consistency / ID-switch rate is UNVERIFIED without ground
truth (spec §6, §59) — this wrapper only proves execution and ID
persistence across frames, nothing about correctness.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

from backend.inference.schemas import BoundingBox


@dataclass
class TrackedPerson:
    track_id: str
    bbox: BoundingBox
    confidence: float
    keypoints_xy: Optional[List[tuple[float, float]]] = None
    keypoints_confidence: Optional[List[float]] = None


class PersonTracker:
    """Wraps a YOLO11-Pose model's built-in `.track()` call (ByteTrack under
    the hood in ultralytics) so tracking + pose come from a single locked
    pipeline stage, per spec §3-4.

    person_confidence: passed through to ultralytics as `conf`. If None
    (default), ultralytics' own default confidence is used — this matches
    the ORIGINAL behavior of this class (no threshold was being applied
    before), so existing callers are unaffected unless they explicitly set
    this. The documented Pose-primary baseline specifies 0.45; pass that
    explicitly when constructing a tracker for that pipeline."""

    def __init__(self, pose_model, person_confidence: Optional[float] = None):
        self.pose_model = pose_model
        self.person_confidence = person_confidence

    def track(
        self,
        frame,
        device: str = "cpu",
        persist: bool = True,
        max_dimension: Optional[int] = None,
        half: bool = False,
    ) -> List[TrackedPerson]:
        orig_h, orig_w = frame.shape[:2]
        scale_x, scale_y = 1.0, 1.0
        infer_source = frame

        if max_dimension is not None and max(orig_h, orig_w) > max_dimension > 0:
            scale = max_dimension / max(orig_h, orig_w)
            new_w = max(32, int(round(orig_w * scale)))
            new_h = max(32, int(round(orig_h * scale)))
            import cv2
            infer_source = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
            scale_x = orig_w / new_w
            scale_y = orig_h / new_h

        # CPU does not support FP16 half precision reliably in PyTorch
        use_half = half and str(device).lower() not in ("cpu", "")

        kwargs = dict(
            source=infer_source,
            persist=persist,
            verbose=False,
            device=device,
            tracker="bytetrack.yaml",
        )
        if use_half:
            kwargs["half"] = True
        if self.person_confidence is not None:
            kwargs["conf"] = self.person_confidence
        results = self.pose_model.track(**kwargs)
        tracked: List[TrackedPerson] = []
        for result in results:
            boxes = getattr(result, "boxes", None)
            keypoints = getattr(result, "keypoints", None)
            if boxes is None or getattr(boxes, "id", None) is None:
                continue  # no track IDs assigned this frame — skip, don't fabricate one
            xyxy = boxes.xyxy.detach().cpu().tolist()
            confs = boxes.conf.detach().cpu().tolist()
            ids = boxes.id.detach().cpu().tolist()
            for i, bbox in enumerate(xyxy):
                kp_xy = None
                kp_conf = None
                if keypoints is not None:
                    try:
                        raw_kps = keypoints.xy[i].detach().cpu().tolist()
                        if getattr(keypoints, "conf", None) is not None:
                            kp_conf = keypoints.conf[i].detach().cpu().tolist()
                        kp_xy = [
                            (
                                max(0.0, min(float(orig_w), float(p[0]) * scale_x)),
                                max(0.0, min(float(orig_h), float(p[1]) * scale_y)),
                            )
                            for p in raw_kps
                        ]
                    except Exception:
                        kp_xy = None
                bx1 = max(0.0, min(float(orig_w), float(bbox[0]) * scale_x))
                by1 = max(0.0, min(float(orig_h), float(bbox[1]) * scale_y))
                bx2 = max(0.0, min(float(orig_w), float(bbox[2]) * scale_x))
                by2 = max(0.0, min(float(orig_h), float(bbox[3]) * scale_y))

                # Refine box to guarantee full coverage of student's head, face, and body
                if kp_xy is not None:
                    valid_kps = [p for idx, p in enumerate(kp_xy) if p[0] > 0 and p[1] > 0
                                 and (kp_conf is None or (idx < len(kp_conf) and kp_conf[idx] >= 0.35))]
                    if valid_kps:
                        min_kx = min(p[0] for p in valid_kps)
                        max_kx = max(p[0] for p in valid_kps)
                        min_ky = min(p[1] for p in valid_kps)
                        max_ky = max(p[1] for p in valid_kps)

                        # Head crown padding above eyes/nose/ears
                        head_kps = [p[1] for idx, p in enumerate(kp_xy) if idx in (0, 1, 2, 3, 4) and p[0] > 0 and p[1] > 0 and (kp_conf is None or (idx < len(kp_conf) and kp_conf[idx] >= 0.35))]
                        shoulder_kps = [p[1] for idx, p in enumerate(kp_xy) if idx in (5, 6) and p[0] > 0 and p[1] > 0 and (kp_conf is None or (idx < len(kp_conf) and kp_conf[idx] >= 0.35))]
                        if head_kps:
                            min_head_y = min(head_kps)
                            if shoulder_kps:
                                head_span = max(15.0, (sum(shoulder_kps) / len(shoulder_kps) - min_head_y) * 0.5)
                            else:
                                head_span = 20.0
                            head_top = max(0.0, min_head_y - head_span)
                            by1 = min(by1, head_top)
                        else:
                            by1 = min(by1, max(0.0, min_ky - 15.0))

                        bx1 = min(bx1, max(0.0, min_kx - 10.0))
                        bx2 = max(bx2, min(float(orig_w), max_kx + 10.0))
                        by2 = max(by2, min(float(orig_h), max_ky + 10.0))

                if bx2 > bx1 and by2 > by1:
                    tracked.append(TrackedPerson(
                        track_id=str(int(ids[i])),
                        bbox=BoundingBox(
                            x1=bx1,
                            y1=by1,
                            x2=bx2,
                            y2=by2,
                        ),
                        confidence=float(confs[i]),
                        keypoints_xy=kp_xy,
                        keypoints_confidence=kp_conf,
                    ))
        return tracked

