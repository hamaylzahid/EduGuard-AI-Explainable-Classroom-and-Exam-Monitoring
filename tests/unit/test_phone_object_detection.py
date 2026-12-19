import pytest
from backend.inference.object_detection import normalize_object_class, ObjectDetection, KNOWN_OD_CLASSES
from backend.inference.schemas import BoundingBox
from backend.inference.association import associate_objects_to_persons
from backend.behavior.extended_rules import ExtendedBehaviorEngine, FrameEvidence, PoseBehaviorLabel, ExtendedRuleConfig


def test_object_class_normalization():
    assert normalize_object_class("cell phone") == "mobile_phone"
    assert normalize_object_class("phone") == "mobile_phone"
    assert normalize_object_class("smartphone") == "mobile_phone"
    assert normalize_object_class("mobile_phone") == "mobile_phone"
    assert normalize_object_class("laptop") == "laptop"
    assert normalize_object_class("notebook") == "laptop"
    assert normalize_object_class("book") == "book"
    assert normalize_object_class("lecture notes") == "lecture_notes"
    assert normalize_object_class("water bottle") == "water_bottle"


def test_object_association_to_person_bbox():
    person_bboxes = {
        "1": BoundingBox(x1=50, y1=50, x2=150, y2=200),
        "2": BoundingBox(x1=300, y1=50, x2=400, y2=200),
    }

    # Phone inside/near person 1
    phone_p1 = ObjectDetection(
        object_class="mobile_phone",
        confidence=0.85,
        bbox=BoundingBox(x1=60, y1=100, x2=80, y2=140),
    )

    # Laptop near person 2
    laptop_p2 = ObjectDetection(
        object_class="laptop",
        confidence=0.90,
        bbox=BoundingBox(x1=310, y1=120, x2=380, y2=190),
    )

    associations = associate_objects_to_persons(
        [phone_p1, laptop_p2],
        person_bboxes,
        max_distance_px=250.0,
    )

    assert len(associations["1"]) == 1
    assert associations["1"][0].object_class == "mobile_phone"
    assert len(associations["2"]) == 1
    assert associations["2"][0].object_class == "laptop"


def test_phone_presence_vs_active_usage_distinction():
    engine = ExtendedBehaviorEngine(ExtendedRuleConfig(phone_usage_persistence_frames=2))

    evidence = FrameEvidence(
        frame_index=1,
        timestamp=0.0,
        track_id="1",
        stable_label=PoseBehaviorLabel.FOCUSED,
        raw_yaw_deg=0.0,
    )

    # Keypoints for track 1: L_WRIST (idx 9) at (70, 110), R_WRIST (idx 10) at (200, 200)
    keypoints_xy = [(0, 0)] * 17
    keypoints_xy[9] = (70.0, 110.0)  # Left wrist near phone
    keypoints_xy[10] = (200.0, 200.0)
    confidences = [0.8] * 17

    phone_obj = ObjectDetection(
        object_class="mobile_phone",
        confidence=0.85,
        bbox=BoundingBox(x1=60, y1=100, x2=80, y2=140),
    )

    # Frame 1: Phone detected near wrist
    sec1 = engine.process_track("1", evidence, keypoints_xy, confidences, [phone_obj])
    assert sec1.mobile_phone_detected is True
    # Needs persistence frames before becoming active usage
    assert sec1.using_mobile_phone is False

    # Frame 2: Sustained wrist proximity
    evidence2 = FrameEvidence(
        frame_index=2,
        timestamp=0.1,
        track_id="1",
        stable_label=PoseBehaviorLabel.FOCUSED,
        raw_yaw_deg=0.0,
    )
    sec2 = engine.process_track("1", evidence2, keypoints_xy, confidences, [phone_obj])
    assert sec2.mobile_phone_detected is True
    assert sec2.using_mobile_phone is True
