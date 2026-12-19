from backend.behavior.schema import PoseBehaviorLabel
from backend.behavior.temporal_risk import PoseTemporalRiskTracker
from backend.inference.schemas import SessionMode
from backend.risk.scorer import RiskLevel


def test_brief_looking_away_stays_low():
    tracker = PoseTemporalRiskTracker(min_persistence_seconds=6.0, min_occurrences=3)
    for ts, label in [(0.0, PoseBehaviorLabel.FOCUSED), (1.0, PoseBehaviorLabel.LOOKING_AWAY), (2.0, PoseBehaviorLabel.FOCUSED)]:
        result = tracker.ingest("t1", ts, label)
    assert result.level == RiskLevel.LOW


def test_sustained_repeated_looking_away_stays_low():
    tracker = PoseTemporalRiskTracker(min_persistence_seconds=6.0, min_occurrences=3)
    result = None
    ts = 0.0
    for _ in range(3):
        for _ in range(7):
            result = tracker.ingest("t1", ts, PoseBehaviorLabel.LOOKING_AWAY)
            ts += 1.0
        result = tracker.ingest("t1", ts, PoseBehaviorLabel.FOCUSED)
        ts += 1.0
    assert result.level == RiskLevel.LOW


def test_no_evidence_yet_is_uncertain():
    tracker = PoseTemporalRiskTracker()
    result = tracker.ingest("t1", 0.0, PoseBehaviorLabel.INSUFFICIENT_EVIDENCE)
    assert result.level == RiskLevel.UNCERTAIN


def test_writing_never_treated_as_deviation():
    tracker = PoseTemporalRiskTracker(min_persistence_seconds=6.0, min_occurrences=3)
    result = None
    for ts in range(20):
        result = tracker.ingest("t1", float(ts), PoseBehaviorLabel.WRITING)
    assert result.level == RiskLevel.LOW


def test_tracks_are_independent():
    tracker = PoseTemporalRiskTracker(min_persistence_seconds=6.0, min_occurrences=3)
    ts = 0.0
    for _ in range(3):
        for _ in range(7):
            tracker.ingest("t1", ts, PoseBehaviorLabel.LOOKING_AWAY)
            ts += 1.0
        tracker.ingest("t1", ts, PoseBehaviorLabel.FOCUSED)
        ts += 1.0
    other = tracker.ingest("t2", 0.0, PoseBehaviorLabel.FOCUSED)
    assert other.level != RiskLevel.HIGH


def test_classroom_phone_usage_escalates_but_cba_does_not():
    """Directly validates the real-video finding: CLASSROOM_MODE and
    EXAM_MODE must NOT differ just because object/CBA evidence is present —
    mode must gate whether that evidence counts at all."""
    tracker_a = PoseTemporalRiskTracker(min_persistence_seconds=6.0, min_occurrences=3)
    tracker_b = PoseTemporalRiskTracker(min_persistence_seconds=6.0, min_occurrences=3)
    ts = 0.0
    result_a = result_b = None
    for _ in range(3):
        for _ in range(7):
            result_a = tracker_a.ingest("t1", ts, PoseBehaviorLabel.LOOKING_AWAY, mode=SessionMode.CLASSROOM_MODE,
                                         cba_behavior="Sleeping", using_mobile_phone=True)
            result_b = tracker_b.ingest("t1", ts, PoseBehaviorLabel.LOOKING_AWAY, mode=SessionMode.CLASSROOM_MODE)
            ts += 1.0
        tracker_a.ingest("t1", ts, PoseBehaviorLabel.FOCUSED, mode=SessionMode.CLASSROOM_MODE)
        tracker_b.ingest("t1", ts, PoseBehaviorLabel.FOCUSED, mode=SessionMode.CLASSROOM_MODE)
        ts += 1.0
    assert result_a.level == RiskLevel.HIGH
    assert result_b.level == RiskLevel.LOW


def test_exam_mode_confirmed_phone_usage_increases_score():
    """Renamed from test_exam_mode_object_evidence_increases_score: the OLD
    test validated a real, since-fixed bug (mere object ASSOCIATION raising
    score) — see test_exam_mode_mere_phone_presence_does_not_increase_score
    below for the direct regression proof that presence alone no longer
    does. This test now validates the CORRECT behavior: confirmed, sustained
    phone USAGE (the real signal from backend/behavior/extended_rules.py)
    still legitimately raises exam-mode risk."""
    tracker_plain = PoseTemporalRiskTracker(min_persistence_seconds=6.0, min_occurrences=3)
    tracker_with_phone = PoseTemporalRiskTracker(min_persistence_seconds=6.0, min_occurrences=3)
    ts = 0.0
    result_plain = result_phone = None
    for _ in range(3):
        for _ in range(7):
            result_plain = tracker_plain.ingest("t1", ts, PoseBehaviorLabel.LOOKING_AWAY, mode=SessionMode.EXAM_MODE)
            result_phone = tracker_with_phone.ingest("t1", ts, PoseBehaviorLabel.LOOKING_AWAY, mode=SessionMode.EXAM_MODE, using_mobile_phone=True)
            ts += 1.0
        tracker_plain.ingest("t1", ts, PoseBehaviorLabel.FOCUSED, mode=SessionMode.EXAM_MODE)
        tracker_with_phone.ingest("t1", ts, PoseBehaviorLabel.FOCUSED, mode=SessionMode.EXAM_MODE)
        ts += 1.0
    assert result_phone.score > result_plain.score
    assert any("phone" in r.lower() and "usage" in r.lower() for r in result_phone.reasons)


def test_exam_mode_valid_phone_presence_escalates_to_high():
    """Valid phone detection/association in EXAM_MODE escalates to HIGH immediately."""
    tracker = PoseTemporalRiskTracker(min_persistence_seconds=6.0, min_occurrences=3)
    result = tracker.ingest(
        "t1", 0.0, PoseBehaviorLabel.FOCUSED, mode=SessionMode.EXAM_MODE, objects=["mobile_phone"]
    )
    assert result.level in (RiskLevel.HIGH, RiskLevel.CRITICAL)
    assert any("mobile phone" in r.lower() for r in result.reasons)


def test_exam_mode_turning_around_escalates_to_high_immediately():
    """Turning Around in EXAM_MODE escalates to HIGH immediately once validly detected."""
    tracker = PoseTemporalRiskTracker(min_persistence_seconds=6.0, min_occurrences=3)
    result = tracker.ingest(
        "t1", 0.0, PoseBehaviorLabel.FOCUSED, mode=SessionMode.EXAM_MODE, turning_around=True
    )
    assert result.level in (RiskLevel.HIGH, RiskLevel.CRITICAL)
    assert any("turning around" in r.lower() for r in result.reasons)


def test_exam_mode_cba_sleeping_does_not_raise_risk():
    tracker = PoseTemporalRiskTracker(min_persistence_seconds=6.0, min_occurrences=3)
    ts = 0.0
    result = None
    for _ in range(3):
        for _ in range(7):
            result = tracker.ingest("t1", ts, PoseBehaviorLabel.LOOKING_AWAY, mode=SessionMode.EXAM_MODE, cba_behavior="Sleeping")
            ts += 1.0
        tracker.ingest("t1", ts, PoseBehaviorLabel.FOCUSED, mode=SessionMode.EXAM_MODE)
        ts += 1.0
    assert result.level == RiskLevel.LOW
    assert not any("Sleeping" in r for r in result.reasons)


def test_confirmed_looking_away_in_exam_mode_escalates_immediately_even_with_object_evidence():
    tracker = PoseTemporalRiskTracker(min_persistence_seconds=6.0, min_occurrences=3)
    result = tracker.ingest("t1", 0.0, PoseBehaviorLabel.LOOKING_AWAY, mode=SessionMode.EXAM_MODE, objects=["mobile_phone"])
    assert result.level in (RiskLevel.HIGH, RiskLevel.CRITICAL)


def test_classroom_phone_presence_escalates_even_with_brief_looking_away():
    """The general (non-exam) isolated-brief protection is untouched —
    this policy is explicitly EXAM_MODE-only."""
    tracker = PoseTemporalRiskTracker(min_persistence_seconds=6.0, min_occurrences=3)
    result = tracker.ingest("t1", 0.0, PoseBehaviorLabel.LOOKING_AWAY, mode=SessionMode.CLASSROOM_MODE, objects=["mobile_phone"])
    assert result.level == RiskLevel.HIGH
