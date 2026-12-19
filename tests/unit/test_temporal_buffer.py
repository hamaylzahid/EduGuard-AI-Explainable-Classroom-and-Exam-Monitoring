from backend.inference.schemas import BehaviorLabel, Observation, SessionMode
from backend.temporal.buffer import TemporalBuffer


def make_obs(track_id, ts, frame_index, behavior=BehaviorLabel.LOOKING_FORWARD):
    return Observation(
        timestamp=ts,
        frame_index=frame_index,
        session_id="s1",
        track_id=track_id,
        behavior=behavior,
        mode=SessionMode.CLASSROOM_MODE,
    )


def test_ingest_and_window_creation():
    buf = TemporalBuffer(window_seconds=10)
    buf.ingest(make_obs("t1", 0.0, 0))
    buf.ingest(make_obs("t1", 1.0, 1))
    window = buf.get_window("t1")
    assert window is not None
    assert len(window.as_list()) == 2


def test_prune_respects_video_time_not_wallclock():
    buf = TemporalBuffer(window_seconds=5)
    # simulate offline video processed "instantly" — video timestamps still
    # 10s apart even though this test executes in milliseconds of wall time
    buf.ingest(make_obs("t1", 0.0, 0))
    buf.ingest(make_obs("t1", 20.0, 200))  # 20s later in VIDEO time
    window = buf.get_window("t1")
    # the first observation (ts=0) should have been pruned since it's older
    # than 20 - 5 = 15s cutoff, purely based on video timestamps
    assert all(o.timestamp >= 15.0 for o in window.as_list())


def test_no_track_id_is_ignored():
    buf = TemporalBuffer(window_seconds=10)
    obs = make_obs(None, 0.0, 0)
    buf.ingest(obs)
    assert buf.active_track_ids() == []


def test_cleanup_stale_removes_track():
    buf = TemporalBuffer(window_seconds=10)
    buf.ingest(make_obs("t1", 0.0, 0))
    removed = buf.cleanup_stale(current_timestamp=100.0, stale_after_seconds=5.0)
    assert removed == ["t1"]
    assert buf.get_window("t1") is None
