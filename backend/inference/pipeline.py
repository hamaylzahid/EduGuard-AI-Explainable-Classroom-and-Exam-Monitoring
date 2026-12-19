"""
Unified inference pipeline (spec §4, §12): ties tracking (Pose+ByteTrack) +
person crop + CBA + full-frame OD + association into per-frame Observation
objects. This is the orchestration layer — it does not itself implement any
model, only wires the already-tested wrapper classes together.

Video-time discipline (spec §15): caller supplies `video_timestamp`
(frame_index / fps for offline video); this module never reads the system
clock.
"""
from __future__ import annotations

from typing import List, Optional

from backend.inference.association import associate_objects_to_persons
from backend.inference.behavior import BehaviorClassifier
from backend.inference.features import compute_pose_features
from backend.inference.fusion import fuse_behavior
from backend.inference.object_detection import ObjectDetector
from backend.inference.pose_behavior import PoseBehaviorTracker
from backend.inference.schemas import (
    BehaviorLabel,
    DetectedObject,
    IdentityState,
    Observation,
    SessionMode,
)
from backend.inference.tracking import PersonTracker


class InferencePipeline:
    def __init__(
        self,
        tracker: PersonTracker,
        behavior_classifier: BehaviorClassifier,
        object_detector: ObjectDetector,
        association_max_distance_px: float,
        device: str = "cpu",
        pose_behavior_tracker: Optional[PoseBehaviorTracker] = None,
    ):
        self.tracker = tracker
        self.behavior_classifier = behavior_classifier
        self.object_detector = object_detector
        self.association_max_distance_px = association_max_distance_px
        self.device = device
        # Owns per-track movement history — one InferencePipeline instance
        # should map to one session/video for this state to make sense.
        self.pose_behavior_tracker = pose_behavior_tracker or PoseBehaviorTracker()

    def process_frame(
        self,
        frame,
        session_id: str,
        frame_index: int,
        video_timestamp: float,
        mode: SessionMode,
        crop_fn,  # callable(frame, bbox) -> crop, injected so this module doesn't hard-depend on PIL
    ) -> List[Observation]:
        tracked_persons = self.tracker.track(frame, device=self.device)
        objects = self.object_detector.detect(frame, device=self.device)

        person_bboxes = {tp.track_id: tp.bbox for tp in tracked_persons}
        associations = associate_objects_to_persons(
            objects, person_bboxes, max_distance_px=self.association_max_distance_px
        )

        observations: List[Observation] = []
        for tp in tracked_persons:
            crop = crop_fn(frame, tp.bbox)
            behavior = BehaviorLabel.UNKNOWN
            behavior_confidence: Optional[float] = None
            if crop is not None:
                prediction = self.behavior_classifier.classify_crop(crop, device=self.device)
                if prediction is not None:
                    behavior = prediction.label
                    behavior_confidence = prediction.confidence

            pose_features = compute_pose_features(tp.keypoints_xy)

            pose_evidence = self.pose_behavior_tracker.compute(
                track_id=tp.track_id,
                keypoints_xy=tp.keypoints_xy,
                keypoints_confidence=None,  # PersonTracker doesn't currently surface per-keypoint confidence separately
                timestamp=video_timestamp,
            )
            fusion_result = fuse_behavior(behavior, behavior_confidence, pose_evidence)

            assoc_objects = associations.get(tp.track_id, [])
            detected_objects = [
                DetectedObject(object_class=o.object_class, confidence=o.confidence, bbox=o.bbox)
                for o in assoc_objects
            ]

            observations.append(Observation(
                timestamp=video_timestamp,
                frame_index=frame_index,
                session_id=session_id,
                track_id=tp.track_id,
                identity_state=IdentityState.UNKNOWN,  # face recognition optional, spec §30 — never force it
                bounding_box=tp.bbox,
                behavior=behavior,
                behavior_confidence=behavior_confidence,
                pose_features=pose_features,
                fusion_agreement=fusion_result.agreement.value,
                fused_confidence=fusion_result.fused_confidence,
                pose_behavior_evidence=fusion_result.evidence_used,
                detected_objects=detected_objects,
                mode=mode,
            ))
        return observations
