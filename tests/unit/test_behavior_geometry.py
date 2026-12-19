from backend.behavior.geometry import (
    compute_head_vertical_position,
    compute_wrist_positions,
    compute_yaw,
    wrist_displacement,
)


def make_kps(nose=(100, 50), l_sh=(80, 100), r_sh=(120, 100), l_wr=(80, 150), r_wr=(120, 150)):
    kps = [None] * 13
    kps[0] = nose
    kps[5], kps[6] = l_sh, r_sh
    kps[9], kps[10] = l_wr, r_wr
    kps[11], kps[12] = (80, 200), (120, 200)
    kps[1], kps[2], kps[3], kps[4] = (95, 40), (105, 40), (90, 45), (110, 45)
    kps[7], kps[8] = (75, 130), (125, 130)
    return kps


def test_yaw_zero_when_nose_centered():
    kps = make_kps(nose=(100, 50), l_sh=(80, 100), r_sh=(120, 100))
    yaw = compute_yaw(kps)
    assert yaw is not None
    assert abs(yaw) < 1.0


def test_yaw_positive_when_nose_shifted_right():
    kps = make_kps(nose=(130, 50), l_sh=(80, 100), r_sh=(120, 100))
    yaw = compute_yaw(kps)
    assert yaw is not None and yaw > 10.0


def test_yaw_none_when_shoulders_missing():
    kps = make_kps()
    kps[5] = (0, 0)  # invalid
    assert compute_yaw(kps) is None


def test_yaw_none_on_degenerate_zero_width_shoulders():
    kps = make_kps(l_sh=(100, 100), r_sh=(100, 100))  # zero width
    assert compute_yaw(kps) is None


def test_head_vertical_position_higher_when_nose_far_above_shoulders():
    high = compute_head_vertical_position(make_kps(nose=(100, 20), l_sh=(80, 100), r_sh=(120, 100)))
    low = compute_head_vertical_position(make_kps(nose=(100, 90), l_sh=(80, 100), r_sh=(120, 100)))
    assert high is not None and low is not None
    assert high > low


def test_wrist_positions_independent_none_when_one_missing():
    kps = make_kps()
    kps[10] = (0, 0)  # right wrist invalid
    left, right = compute_wrist_positions(kps)
    assert left is not None
    assert right is None  # missing wrist is None, not fabricated as "at rest"


def test_missing_keypoints_confidence_gating():
    kps = make_kps()
    # low confidence on nose should block yaw even though coordinates look valid
    confidences = [0.1] + [0.9] * 12
    assert compute_yaw(kps, confidences, min_kp_conf=0.35) is None


def test_wrist_displacement_none_if_either_missing():
    assert wrist_displacement(None, (1.0, 1.0)) is None
    assert wrist_displacement((1.0, 1.0), None) is None


def test_wrist_displacement_computed_when_both_present():
    d = wrist_displacement((0.0, 0.0), (3.0, 4.0))
    assert d == 5.0
