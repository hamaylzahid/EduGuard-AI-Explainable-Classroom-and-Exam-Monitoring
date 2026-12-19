from backend.inference.fusion import Agreement, fuse_behavior
from backend.inference.pose_behavior import PoseBehaviorEvidence
from backend.inference.schemas import BehaviorLabel


def test_raising_hand_supported_when_wrist_above_shoulder():
    evidence = PoseBehaviorEvidence(wrist_above_shoulder=True)
    result = fuse_behavior(BehaviorLabel.RAISING_HAND, 0.8, evidence)
    assert result.agreement == Agreement.SUPPORTED
    assert result.fused_confidence > 0.8  # boosted, not averaged down


def test_raising_hand_contradicted_when_wrist_not_raised():
    evidence = PoseBehaviorEvidence(wrist_above_shoulder=False)
    result = fuse_behavior(BehaviorLabel.RAISING_HAND, 0.8, evidence)
    assert result.agreement == Agreement.CONTRADICTED
    assert result.fused_confidence < 0.8  # penalized, disagreement preserved not hidden


def test_raising_hand_insufficient_evidence_when_no_wrist_data():
    evidence = PoseBehaviorEvidence(wrist_above_shoulder=None)
    result = fuse_behavior(BehaviorLabel.RAISING_HAND, 0.8, evidence)
    assert result.agreement == Agreement.INSUFFICIENT_EVIDENCE
    assert result.fused_confidence == 0.8  # unchanged, not silently boosted or penalized


def test_sleeping_supported_when_head_down_and_low_movement():
    evidence = PoseBehaviorEvidence(head_down_score=20.0, low_movement=True)
    result = fuse_behavior(BehaviorLabel.SLEEPING, 0.9, evidence, head_down_threshold=12.0)
    assert result.agreement == Agreement.SUPPORTED


def test_sleeping_contradicted_when_head_not_down():
    evidence = PoseBehaviorEvidence(head_down_score=2.0, low_movement=True)
    result = fuse_behavior(BehaviorLabel.SLEEPING, 0.9, evidence, head_down_threshold=12.0)
    assert result.agreement == Agreement.CONTRADICTED
    assert result.fused_confidence < 0.9


def test_sleeping_contradicted_by_active_movement_despite_head_down():
    """Head-down but clearly moving contradicts Sleeping — this is the
    behavior-specific rule the spec asked for, not a blind average."""
    evidence = PoseBehaviorEvidence(head_down_score=20.0, low_movement=False)
    result = fuse_behavior(BehaviorLabel.SLEEPING, 0.9, evidence, head_down_threshold=12.0)
    assert result.agreement != Agreement.SUPPORTED


def test_turning_around_supported_by_large_yaw():
    evidence = PoseBehaviorEvidence(yaw_deg=45.0)
    result = fuse_behavior(BehaviorLabel.TURNING_AROUND, 0.85, evidence, yaw_threshold=20.0)
    assert result.agreement == Agreement.SUPPORTED


def test_turning_around_contradicted_by_small_yaw():
    evidence = PoseBehaviorEvidence(yaw_deg=3.0)
    result = fuse_behavior(BehaviorLabel.TURNING_AROUND, 0.85, evidence, yaw_threshold=20.0)
    assert result.agreement == Agreement.CONTRADICTED


def test_behaviors_without_defined_rule_report_not_defined_not_agreement():
    evidence = PoseBehaviorEvidence(yaw_deg=0.0, head_down_score=0.0, wrist_above_shoulder=False)
    for label in (BehaviorLabel.LOOKING_FORWARD, BehaviorLabel.READING, BehaviorLabel.WRITING, BehaviorLabel.STANDING):
        result = fuse_behavior(label, 0.7, evidence)
        assert result.agreement == Agreement.NOT_DEFINED
        assert result.fused_confidence == 0.7  # never silently altered without a real rule


def test_fusion_never_blindly_averages_confidences():
    """The core requirement: fusion is not (cba_conf + pose_conf) / 2 —
    Pose doesn't even produce its own competing confidence number; it
    produces discrete evidence that the CBA confidence is adjusted against
    via explicit rules."""
    evidence_support = PoseBehaviorEvidence(wrist_above_shoulder=True)
    evidence_contradict = PoseBehaviorEvidence(wrist_above_shoulder=False)
    supported = fuse_behavior(BehaviorLabel.RAISING_HAND, 0.5, evidence_support)
    contradicted = fuse_behavior(BehaviorLabel.RAISING_HAND, 0.5, evidence_contradict)
    # same starting CBA confidence, different pose evidence -> different outcomes,
    # and neither equals a naive average with some fixed "pose confidence"
    assert supported.fused_confidence != contradicted.fused_confidence
    assert supported.fused_confidence > 0.5 > contradicted.fused_confidence
