from backend.inference.behavior import BehaviorPrediction
from backend.inference.object_detection import ObjectDetection
from backend.inference.pipeline import InferencePipeline
from backend.inference.schemas import BehaviorLabel, BoundingBox, SessionMode
from backend.inference.tracking import TrackedPerson


class FakeTracker:
    def __init__(self, tracked):
        self._tracked = tracked

    def track(self, frame, device="cpu"):
        return self._tracked


class FakeBehaviorClassifier:
    def __init__(self, prediction):
        self._prediction = prediction

    def classify_crop(self, crop, device="cpu"):
        return self._prediction


class FakeObjectDetector:
    def __init__(self, detections):
        self._detections = detections

    def detect(self, frame, device="cpu"):
        return self._detections


def test_pipeline_produces_one_observation_per_tracked_person():
    tracked = [
        TrackedPerson(track_id="1", bbox=BoundingBox(x1=0, y1=0, x2=100, y2=200), confidence=0.9, keypoints_xy=None),
        TrackedPerson(track_id="2", bbox=BoundingBox(x1=300, y1=0, x2=400, y2=200), confidence=0.85, keypoints_xy=None),
    ]
    pipeline = InferencePipeline(
        tracker=FakeTracker(tracked),
        behavior_classifier=FakeBehaviorClassifier(BehaviorPrediction(label=BehaviorLabel.WRITING, confidence=0.8)),
        object_detector=FakeObjectDetector([]),
        association_max_distance_px=250,
    )
    observations = pipeline.process_frame(
        frame="fake_frame", session_id="s1", frame_index=10, video_timestamp=1.0,
        mode=SessionMode.CLASSROOM_MODE, crop_fn=lambda frame, bbox: "fake_crop",
    )
    assert len(observations) == 2
    assert all(o.behavior == BehaviorLabel.WRITING for o in observations)
    assert {o.track_id for o in observations} == {"1", "2"}


def test_pipeline_associates_object_to_correct_track():
    tracked = [
        TrackedPerson(track_id="1", bbox=BoundingBox(x1=0, y1=0, x2=100, y2=200), confidence=0.9),
        TrackedPerson(track_id="2", bbox=BoundingBox(x1=500, y1=500, x2=600, y2=700), confidence=0.9),
    ]
    phone = ObjectDetection(object_class="mobile_phone", confidence=0.9, bbox=BoundingBox(x1=10, y1=10, x2=20, y2=20))
    pipeline = InferencePipeline(
        tracker=FakeTracker(tracked),
        behavior_classifier=FakeBehaviorClassifier(None),
        object_detector=FakeObjectDetector([phone]),
        association_max_distance_px=250,
    )
    observations = pipeline.process_frame(
        frame="f", session_id="s1", frame_index=0, video_timestamp=0.0,
        mode=SessionMode.EXAM_MODE, crop_fn=lambda frame, bbox: None,
    )
    track1 = next(o for o in observations if o.track_id == "1")
    track2 = next(o for o in observations if o.track_id == "2")
    assert len(track1.detected_objects) == 1
    assert track1.detected_objects[0].object_class == "mobile_phone"
    assert len(track2.detected_objects) == 0


def test_pipeline_handles_missing_crop_gracefully():
    tracked = [TrackedPerson(track_id="1", bbox=BoundingBox(x1=0, y1=0, x2=10, y2=10), confidence=0.9)]
    pipeline = InferencePipeline(
        tracker=FakeTracker(tracked),
        behavior_classifier=FakeBehaviorClassifier(BehaviorPrediction(label=BehaviorLabel.WRITING, confidence=0.9)),
        object_detector=FakeObjectDetector([]),
        association_max_distance_px=250,
    )
    observations = pipeline.process_frame(
        frame="f", session_id="s1", frame_index=0, video_timestamp=0.0,
        mode=SessionMode.CLASSROOM_MODE, crop_fn=lambda frame, bbox: None,  # crop failed
    )
    assert observations[0].behavior == BehaviorLabel.UNKNOWN  # never fabricated


def test_pipeline_populates_fusion_evidence_on_observation():
    """Confirms the fusion layer (backend/inference/fusion.py) is actually
    wired into the pipeline output, not just unit-tested in isolation."""
    keypoints = [
        (100, 50), (95, 40), (105, 40), (90, 45), (110, 45),   # nose, eyes, ears
        (80, 100), (120, 100),   # shoulders
        (75, 130), (125, 130),   # elbows
        (80, 30), (120, 150),    # wrists — LEFT wrist raised above left shoulder
        (80, 200), (120, 200),   # hips
    ]
    tracked = [TrackedPerson(
        track_id="1", bbox=BoundingBox(x1=0, y1=0, x2=200, y2=250), confidence=0.9, keypoints_xy=keypoints,
    )]
    pipeline = InferencePipeline(
        tracker=FakeTracker(tracked),
        behavior_classifier=FakeBehaviorClassifier(BehaviorPrediction(label=BehaviorLabel.RAISING_HAND, confidence=0.8)),
        object_detector=FakeObjectDetector([]),
        association_max_distance_px=250,
    )
    observations = pipeline.process_frame(
        frame="f", session_id="s1", frame_index=0, video_timestamp=0.0,
        mode=SessionMode.EXAM_MODE, crop_fn=lambda frame, bbox: "crop",
    )
    obs = observations[0]
    assert obs.behavior == BehaviorLabel.RAISING_HAND  # CBA label preserved, not overwritten by fusion
    assert obs.fusion_agreement == "SUPPORTED"
    assert obs.fused_confidence is not None and obs.fused_confidence > 0.8
    assert obs.pose_behavior_evidence.get("wrist_above_shoulder") is True
