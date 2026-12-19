from backend.inference.schemas import BehaviorLabel, SessionMode
from backend.risk.scorer import RiskLevel, score_pattern
from backend.temporal.analyzer import BehaviorPattern


def make_pattern(**overrides):
    base = dict(
        track_id="t1",
        dominant_behavior=BehaviorLabel.TURNING_AROUND,
        occurrences=1,
        total_persistence_seconds=1.0,
        longest_run_seconds=1.0,
        has_object_evidence=False,
        object_classes_seen=[],
        window_start=0.0,
        window_end=1.0,
        is_isolated_brief=True,
    )
    base.update(overrides)
    return BehaviorPattern(**base)


def test_isolated_brief_never_exceeds_low():
    pattern = make_pattern(is_isolated_brief=True)
    result = score_pattern(pattern, SessionMode.EXAM_MODE, 0.35, 0.60, 0.85)
    assert result.level == RiskLevel.LOW


def test_persistent_pattern_can_reach_high_in_exam_mode():
    pattern = make_pattern(
        is_isolated_brief=False,
        occurrences=5,
        total_persistence_seconds=25.0,
        longest_run_seconds=10.0,
        has_object_evidence=True,
        object_classes_seen=["mobile_phone"],
    )
    result = score_pattern(pattern, SessionMode.EXAM_MODE, 0.35, 0.60, 0.85)
    assert result.level in (RiskLevel.HIGH, RiskLevel.CRITICAL)
    assert any("mobile_phone" in r for r in result.reasons)


def test_object_evidence_ignored_outside_exam_mode_for_score_boost():
    pattern_exam = make_pattern(
        is_isolated_brief=False, occurrences=5, total_persistence_seconds=25.0,
        longest_run_seconds=10.0, has_object_evidence=True, object_classes_seen=["mobile_phone"],
    )
    pattern_classroom = make_pattern(
        is_isolated_brief=False, occurrences=5, total_persistence_seconds=25.0,
        longest_run_seconds=10.0, has_object_evidence=True, object_classes_seen=["mobile_phone"],
    )
    exam_result = score_pattern(pattern_exam, SessionMode.EXAM_MODE, 0.35, 0.60, 0.85)
    classroom_result = score_pattern(pattern_classroom, SessionMode.CLASSROOM_MODE, 0.35, 0.60, 0.85)
    assert exam_result.score > classroom_result.score


def test_no_observations_is_uncertain_not_low():
    pattern = make_pattern(dominant_behavior=None, is_isolated_brief=True)
    result = score_pattern(pattern, SessionMode.CLASSROOM_MODE, 0.35, 0.60, 0.85)
    assert result.level == RiskLevel.UNCERTAIN
