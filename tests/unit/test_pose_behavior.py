from backend.inference.pose_behavior import PoseBehaviorTracker

# COCO-17 order: nose,l_eye,r_eye,l_ear,r_ear,l_sh,r_sh,l_elb,r_elb,l_wr,r_wr,l_hip,r_hip,l_knee,r_knee,l_ank,r_ank


def make_keypoints(l_wrist_y=150, r_wrist_y=150, l_shoulder_y=100, r_shoulder_y=100, nose=(100, 50)):
    return [
        nose,          # nose
        (95, 40), (105, 40),   # eyes
        (90, 45), (110, 45),   # ears
        (80, l_shoulder_y), (120, r_shoulder_y),   # shoulders
        (75, l_shoulder_y + 30), (125, r_shoulder_y + 30),  # elbows
        (80, l_wrist_y), (120, r_wrist_y),  # wrists
        (80, 200), (120, 200),  # hips
    ]


def test_wrist_above_shoulder_detected():
    tracker = PoseBehaviorTracker()
    # wrist y much smaller than shoulder y -> wrist is above (image coords: smaller y = higher)
    kps = make_keypoints(l_wrist_y=30, r_wrist_y=150, l_shoulder_y=100, r_shoulder_y=100)
    evidence = tracker.compute("t1", kps, None, timestamp=0.0)
    assert evidence.wrist_above_shoulder is True


def test_wrist_below_shoulder_not_raised():
    tracker = PoseBehaviorTracker()
    kps = make_keypoints(l_wrist_y=180, r_wrist_y=180, l_shoulder_y=100, r_shoulder_y=100)
    evidence = tracker.compute("t1", kps, None, timestamp=0.0)
    assert evidence.wrist_above_shoulder is False


def test_insufficient_keypoints_returns_none_fields():
    tracker = PoseBehaviorTracker()
    evidence = tracker.compute("t1", [(1, 1), (2, 2)], None, timestamp=0.0)
    assert evidence.wrist_above_shoulder is None
    assert evidence.head_down_score is None


def test_no_keypoints_at_all():
    tracker = PoseBehaviorTracker()
    evidence = tracker.compute("t1", None, None, timestamp=0.0)
    assert evidence.wrist_above_shoulder is None
    assert evidence.visible_keypoint_count == 0


def test_movement_requires_previous_frame():
    tracker = PoseBehaviorTracker()
    kps = make_keypoints()
    first = tracker.compute("t1", kps, None, timestamp=0.0)
    assert first.movement_px_per_sec is None  # no prior frame yet


def test_large_movement_detected_between_frames():
    tracker = PoseBehaviorTracker(low_movement_px_per_sec_threshold=15.0)
    kps1 = make_keypoints()
    kps2 = [(x + 100, y + 100) for x, y in kps1]  # large shift
    tracker.compute("t1", kps1, None, timestamp=0.0)
    second = tracker.compute("t1", kps2, None, timestamp=1.0)  # 1 second later
    assert second.movement_px_per_sec is not None
    assert second.movement_px_per_sec > 15.0
    assert second.low_movement is False


def test_small_movement_flagged_low():
    tracker = PoseBehaviorTracker(low_movement_px_per_sec_threshold=15.0)
    kps1 = make_keypoints()
    kps2 = [(x + 0.5, y + 0.5) for x, y in kps1]  # tiny shift
    tracker.compute("t1", kps1, None, timestamp=0.0)
    second = tracker.compute("t1", kps2, None, timestamp=1.0)
    assert second.low_movement is True


def test_different_tracks_have_independent_history():
    tracker = PoseBehaviorTracker()
    kps = make_keypoints()
    tracker.compute("t1", kps, None, timestamp=0.0)
    # a brand-new track t2 should have no movement data yet, unaffected by t1's history
    second = tracker.compute("t2", kps, None, timestamp=0.0)
    assert second.movement_px_per_sec is None
