from backend.inference.features import compute_pose_features


def test_insufficient_keypoints_returns_all_none():
    features = compute_pose_features(keypoints_xy=[(1, 1), (2, 2)])
    assert features.yaw_deg is None
    assert features.pitch_deg is None


def test_empty_keypoints_returns_all_none():
    features = compute_pose_features(keypoints_xy=None)
    assert features.yaw_deg is None
    assert features.keypoints_visible_count is None


def test_symmetric_face_yields_near_zero_yaw():
    # nose centered between eyes -> yaw near 0
    keypoints = [
        (100, 50),   # nose
        (90, 40),    # left_eye
        (110, 40),   # right_eye
        (85, 45),    # left_ear
        (115, 45),   # right_ear
        (80, 100),   # left_shoulder
        (120, 100),  # right_shoulder
    ]
    features = compute_pose_features(keypoints_xy=keypoints)
    assert features.yaw_deg is not None
    assert abs(features.yaw_deg) < 5.0


def test_asymmetric_face_yields_nonzero_yaw():
    # nose shifted far right of eye midpoint -> yaw should be meaningfully nonzero
    keypoints = [
        (130, 50),   # nose shifted right
        (90, 40),    # left_eye
        (110, 40),   # right_eye
        (85, 45),
        (115, 45),
        (80, 100),
        (120, 100),
    ]
    features = compute_pose_features(keypoints_xy=keypoints)
    assert features.yaw_deg is not None
    assert features.yaw_deg > 10.0


def test_visible_count_reported():
    keypoints = [(1, 1), (2, 2), (3, 3), (0, 0), (0, 0), (6, 6), (7, 7)]
    features = compute_pose_features(keypoints_xy=keypoints)
    assert features.keypoints_visible_count == 5  # two (0,0) treated as not visible
