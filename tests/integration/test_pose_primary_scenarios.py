"""
Scenario tests matching architecture-direction §24's required testing
matrix, run against SYNTHETIC keypoint sequences (no real video/weights
exist in this sandbox — see documentation/VERIFICATION_MATRIX.md). These
prove the pose-primary decision logic is internally consistent and matches
the documented rules; they do NOT prove real-world accuracy, which needs
the real-video run per architecture-direction step 11.
"""
from backend.behavior.pose_primary import PosePrimaryBehaviorEngine
from backend.behavior.schema import PoseBehaviorLabel, PosePrimaryConfig

FAST_CONFIG = PosePrimaryConfig(
    yaw_persistence_frames=3, min_behavior_persistence_frames=2, label_history_len=5,
)


def kps(nose=(100, 50), l_sh=(80, 100), r_sh=(120, 100), l_wr=(80, 150), r_wr=(120, 150)):
    k = [None] * 13
    k[0] = nose
    k[5], k[6] = l_sh, r_sh
    k[9], k[10] = l_wr, r_wr
    k[11], k[12] = (80, 200), (120, 200)
    k[1], k[2], k[3], k[4] = (95, 40), (105, 40), (90, 45), (110, 45)
    k[7], k[8] = (75, 130), (125, 130)
    return k


def run_sequence(engine, track_id, frame_kps_list, fps=10.0):
    last = None
    for i, k in enumerate(frame_kps_list):
        last = engine.process(track_id, k, None, frame_index=i, timestamp=i / fps)
    return last


# A. Focused student
def test_focused_student():
    engine = PosePrimaryBehaviorEngine(FAST_CONFIG)
    frames = [kps()] * 6
    result = run_sequence(engine, "A", frames)
    assert result.stable_label == PoseBehaviorLabel.FOCUSED


# C/D. Looking left / right persistently -> Looking Away
def test_looking_left_persistent():
    engine = PosePrimaryBehaviorEngine(FAST_CONFIG)
    frames = [kps()] * 2 + [kps(nose=(60, 50))] * 6  # nose shifted far left of shoulder center
    result = run_sequence(engine, "C", frames)
    assert result.stable_label == PoseBehaviorLabel.LOOKING_AWAY


def test_looking_right_persistent():
    engine = PosePrimaryBehaviorEngine(FAST_CONFIG)
    frames = [kps()] * 2 + [kps(nose=(140, 50))] * 6
    result = run_sequence(engine, "D", frames)
    assert result.stable_label == PoseBehaviorLabel.LOOKING_AWAY


# E. Brief glance should remain Focused
def test_brief_glance_stays_focused():
    engine = PosePrimaryBehaviorEngine(FAST_CONFIG)
    frames = [kps()] * 3 + [kps(nose=(140, 50))] * 1 + [kps()] * 5  # single-frame glance
    result = run_sequence(engine, "E", frames)
    assert result.stable_label == PoseBehaviorLabel.FOCUSED


# B/G/H. Writing (both hands, left-only, right-only)
def _writing_frames(active_wrist="both", n=8):
    frames = []
    for i in range(n):
        offset = (i % 2) * 3  # alternate small movement each frame
        l_wr = (80 + offset, 150) if active_wrist in ("both", "left") else (80, 150)
        r_wr = (120 - offset, 150) if active_wrist in ("both", "right") else (120, 150)
        # head-down: nose lower relative to shoulders than the initial upright frames
        frames.append(kps(nose=(100, 85), l_wr=l_wr, r_wr=r_wr))
    return frames


def test_writing_both_hands():
    engine = PosePrimaryBehaviorEngine(FAST_CONFIG)
    upright = [kps(nose=(100, 30))] * 3  # establish an upright reference first
    frames = upright + _writing_frames("both")
    result = run_sequence(engine, "B", frames)
    assert result.stable_label == PoseBehaviorLabel.WRITING


def test_writing_left_hand_only():
    engine = PosePrimaryBehaviorEngine(FAST_CONFIG)
    upright = [kps(nose=(100, 30))] * 3
    frames = upright + _writing_frames("left")
    result = run_sequence(engine, "G", frames)
    assert result.stable_label == PoseBehaviorLabel.WRITING


def test_writing_right_hand_only():
    engine = PosePrimaryBehaviorEngine(FAST_CONFIG)
    upright = [kps(nose=(100, 30))] * 3
    frames = upright + _writing_frames("right")
    result = run_sequence(engine, "H", frames)
    assert result.stable_label == PoseBehaviorLabel.WRITING


# F. Head down but no wrist movement -> must NOT automatically become Writing
def test_head_down_without_wrist_movement_is_not_writing():
    engine = PosePrimaryBehaviorEngine(FAST_CONFIG)
    upright = [kps(nose=(100, 30))] * 3
    still_head_down = [kps(nose=(100, 85), l_wr=(80, 150), r_wr=(120, 150))] * 8  # wrists never move
    result = run_sequence(engine, "F", upright + still_head_down)
    assert result.stable_label != PoseBehaviorLabel.WRITING


# I. Pausing mid-writing should not instantly flip to something unrelated
def test_writing_pause_does_not_instantly_flip():
    engine = PosePrimaryBehaviorEngine(FAST_CONFIG)
    upright = [kps(nose=(100, 30))] * 3
    writing = _writing_frames("both", n=6)
    pause = [kps(nose=(100, 85), l_wr=(80, 150), r_wr=(120, 150))] * 1  # ONE still frame mid-writing
    more_writing = _writing_frames("both", n=4)
    result = run_sequence(engine, "I", upright + writing + pause + more_writing)
    # should still end up Writing (or at minimum not have jumped to Looking Away)
    assert result.stable_label != PoseBehaviorLabel.LOOKING_AWAY


# M. Partially occluded student -> no fabricated behavior
def test_missing_keypoints_never_fabricates_behavior():
    engine = PosePrimaryBehaviorEngine(FAST_CONFIG)
    broken_kps = [None] * 13  # nothing usable
    result = engine.process("M", broken_kps, None, frame_index=0, timestamp=0.0)
    assert result.candidate_label == PoseBehaviorLabel.INSUFFICIENT_EVIDENCE
    assert result.insufficient_evidence_reason is not None


# O. Two students overlapping -> independent track states
def test_two_overlapping_tracks_do_not_share_state():
    engine = PosePrimaryBehaviorEngine(FAST_CONFIG)
    upright = [kps(nose=(100, 30))] * 3
    writing_frames = upright + _writing_frames("both")
    focused_frames = [kps()] * 8

    for i, (wk, fk) in enumerate(zip(writing_frames, focused_frames)):
        writing_result = engine.process("student_writing", wk, None, frame_index=i, timestamp=i / 10.0)
        focused_result = engine.process("student_focused", fk, None, frame_index=i, timestamp=i / 10.0)

    assert writing_result.stable_label == PoseBehaviorLabel.WRITING
    assert focused_result.stable_label == PoseBehaviorLabel.FOCUSED


# Supplementary CBA: disagreement is preserved, never forces consensus
def test_cba_disagreement_preserved_not_forced():
    engine = PosePrimaryBehaviorEngine(FAST_CONFIG)
    upright = [kps(nose=(100, 30))] * 3
    frames = upright + _writing_frames("both")
    last = None
    for i, k in enumerate(frames):
        last = engine.process(
            "P", k, None, frame_index=i, timestamp=i / 10.0,
            cba_behavior="Reading", cba_confidence=0.9,  # CBA disagrees with Pose's Writing conclusion
        )
    assert last.stable_label == PoseBehaviorLabel.WRITING  # pose-primary decision NOT overridden
    assert last.cba_behavior == "Reading"  # disagreement preserved, not discarded
    assert last.agreement is False  # explicitly recorded as disagreement, not hidden
