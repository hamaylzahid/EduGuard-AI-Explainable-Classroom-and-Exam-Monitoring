from backend.risk.scorer import RiskLevel, RiskResult
from backend.temporal.events import EventEngine
from backend.inference.schemas import SessionMode


def make_risk(level, score, ts_reason="ongoing high risk"):
    return RiskResult(track_id="t1", level=level, score=score, reasons=[ts_reason], mode=SessionMode.EXAM_MODE)


def test_continuous_high_risk_produces_one_event_not_many():
    engine = EventEngine(cooldown_seconds=20, dedup_gap_seconds=5)
    opened = []
    for ts in range(0, 30):  # 30 consecutive HIGH observations, 1s apart
        ev = engine.ingest(make_risk(RiskLevel.HIGH, 0.7), timestamp=float(ts), dominant_behavior="Turning_Around")
        if ev:
            opened.append(ev)
    assert len(opened) == 1
    assert opened[0].status == "OPEN"
    # close it out
    engine.ingest(make_risk(RiskLevel.LOW, 0.1), timestamp=30.0, dominant_behavior="Looking_Forward")
    assert len(engine.closed_events) == 1
    closed = engine.closed_events[0]
    assert closed.duration_seconds == 29.0  # 0..29 inclusive of last HIGH obs


def test_cooldown_blocks_identical_repeat_event():
    engine = EventEngine(cooldown_seconds=20, dedup_gap_seconds=5)
    # first event: 0-5s high risk
    for ts in range(0, 6):
        engine.ingest(make_risk(RiskLevel.HIGH, 0.7), timestamp=float(ts), dominant_behavior="Turning_Around")
    engine.ingest(make_risk(RiskLevel.LOW, 0.1), timestamp=6.0, dominant_behavior="Looking_Forward")
    assert len(engine.closed_events) == 1

    # same pattern re-appears at t=10 (within 20s cooldown) -> should NOT open new event
    ev = engine.ingest(make_risk(RiskLevel.HIGH, 0.7), timestamp=10.0, dominant_behavior="Turning_Around")
    assert ev is None


def test_materially_different_pattern_can_open_new_event_even_in_cooldown():
    engine = EventEngine(cooldown_seconds=20, dedup_gap_seconds=5)
    for ts in range(0, 6):
        engine.ingest(make_risk(RiskLevel.HIGH, 0.7), timestamp=float(ts), dominant_behavior="Turning_Around")
    engine.ingest(make_risk(RiskLevel.LOW, 0.1), timestamp=6.0, dominant_behavior="Looking_Forward")
    assert len(engine.closed_events) == 1

    # different signature (different dominant behavior) at t=8, still within cooldown
    ev = engine.ingest(
        make_risk(RiskLevel.CRITICAL, 0.9), timestamp=8.0, dominant_behavior="Sleeping"
    )
    assert ev is not None


def test_force_close_persists_event_still_open_on_the_final_frame():
    """Regression test for a real bug: an event still OPEN on the very
    last processed frame (finalize's timestamp == that event's own
    end_time) was silently never persisted, because close_stale's
    strictly-greater-than gap comparison never fires when the gap is
    exactly zero. force_close() must close it unconditionally."""
    engine = EventEngine(cooldown_seconds=20, dedup_gap_seconds=5)
    for ts in range(0, 10):  # sustained HIGH risk right up to the last frame
        engine.ingest(make_risk(RiskLevel.HIGH, 0.7), timestamp=float(ts), dominant_behavior="Turning_Around")
    assert len(engine.closed_events) == 0  # still open — risk never dropped

    # the buggy call that used to silently do nothing:
    engine.close_stale("t1", current_timestamp=9.0, gap_seconds=0.0)
    assert len(engine.closed_events) == 0  # confirms the bug is real, not already-fixed by close_stale

    engine.force_close("t1")
    assert len(engine.closed_events) == 1
    assert engine.closed_events[0].end_time == 9.0


def test_force_close_is_a_safe_noop_when_nothing_is_open():
    engine = EventEngine(cooldown_seconds=20, dedup_gap_seconds=5)
    engine.force_close("no-such-track")  # must not raise
    assert engine.closed_events == []
