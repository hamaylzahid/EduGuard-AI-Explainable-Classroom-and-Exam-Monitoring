from backend.inference.schemas import BehaviorLabel, Observation, SessionMode
from backend.temporal.analyzer import analyze_window
from backend.temporal.buffer import ObservationWindow


def make_obs(ts, behavior):
    return Observation(
        timestamp=ts,
        frame_index=int(ts * 10),
        session_id="s1",
        track_id="t1",
        behavior=behavior,
        mode=SessionMode.CLASSROOM_MODE,
    )


def test_single_brief_deviation_is_isolated():
    """Spec §16: Looking forward, looking forward, brief gaze deviation,
    looking forward, looking forward -> must NOT escalate."""
    window = ObservationWindow(track_id="t1")
    seq = [
        (0.0, BehaviorLabel.LOOKING_FORWARD),
        (1.0, BehaviorLabel.LOOKING_FORWARD),
        (2.0, BehaviorLabel.TURNING_AROUND),  # brief, 1s
        (3.0, BehaviorLabel.LOOKING_FORWARD),
        (4.0, BehaviorLabel.LOOKING_FORWARD),
    ]
    for ts, b in seq:
        window.add(make_obs(ts, b))

    pattern = analyze_window(window, min_persistence_seconds=6.0, min_occurrences=3)
    assert pattern.is_isolated_brief is True


def test_persistent_repeated_pattern_is_not_isolated():
    """Spec §17: repeated + persistent deviation may become a pattern."""
    window = ObservationWindow(track_id="t1")
    ts = 0.0
    # three separate deviation runs of ~2.5s each with gaps -> occurrences=3
    for _ in range(3):
        for _ in range(3):  # 3 samples per run at 1s apart-ish
            window.add(make_obs(ts, BehaviorLabel.TURNING_AROUND))
            ts += 1.0
        window.add(make_obs(ts, BehaviorLabel.LOOKING_FORWARD))
        ts += 1.0

    pattern = analyze_window(window, min_persistence_seconds=6.0, min_occurrences=3)
    assert pattern.occurrences == 3
    assert pattern.is_isolated_brief is False


def test_sustained_single_long_run_is_not_isolated():
    window = ObservationWindow(track_id="t1")
    for i in range(10):
        window.add(make_obs(float(i), BehaviorLabel.SLEEPING))
    pattern = analyze_window(window, min_persistence_seconds=6.0, min_occurrences=3)
    assert pattern.longest_run_seconds >= 6.0
    assert pattern.is_isolated_brief is False


def test_empty_window_returns_uncertain_shape():
    window = ObservationWindow(track_id="t1")
    pattern = analyze_window(window, min_persistence_seconds=6.0, min_occurrences=3)
    assert pattern.dominant_behavior is None
    assert pattern.is_isolated_brief is True
