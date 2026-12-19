from backend.behavior.schema import PoseBehaviorLabel
from backend.behavior.temporal import TemporalStabilizer


def test_brief_candidate_change_does_not_flip_stable_label():
    stabilizer = TemporalStabilizer(default_persistence_frames=3)
    # one frame of LOOKING_AWAY shouldn't flip anything away from the default start state
    stable, _ = stabilizer.update("t1", PoseBehaviorLabel.LOOKING_AWAY)
    assert stable != PoseBehaviorLabel.LOOKING_AWAY  # needs 3 consistent frames first


def test_persistent_candidate_eventually_becomes_stable():
    stabilizer = TemporalStabilizer(default_persistence_frames=3)
    for _ in range(3):
        stable, _ = stabilizer.update("t1", PoseBehaviorLabel.LOOKING_AWAY)
    assert stable == PoseBehaviorLabel.LOOKING_AWAY


def test_flickering_candidates_never_stabilize():
    stabilizer = TemporalStabilizer(default_persistence_frames=3)
    sequence = [PoseBehaviorLabel.FOCUSED, PoseBehaviorLabel.LOOKING_AWAY] * 5
    stable = None
    for label in sequence:
        stable, _ = stabilizer.update("t1", label)
    # alternating every frame never accumulates 3 consecutive matches for
    # the same candidate, so stable label should remain the initial default
    assert stable == PoseBehaviorLabel.INSUFFICIENT_EVIDENCE


def test_tracks_have_independent_stabilizer_state():
    stabilizer = TemporalStabilizer(default_persistence_frames=2)
    for _ in range(2):
        stabilizer.update("t1", PoseBehaviorLabel.WRITING)
    # t2 has seen nothing yet — must not inherit t1's stable label
    stable_t2, _ = stabilizer.update("t2", PoseBehaviorLabel.FOCUSED)
    stable_t1, _ = stabilizer.update("t1", PoseBehaviorLabel.WRITING)
    assert stable_t1 == PoseBehaviorLabel.WRITING
    assert stable_t2 != PoseBehaviorLabel.WRITING


def test_asymmetric_enter_persistence_override():
    # Looking Away requires 5 frames to ENTER but only 1 to remain once stable
    stabilizer = TemporalStabilizer(
        default_persistence_frames=1,
        enter_persistence_overrides={PoseBehaviorLabel.LOOKING_AWAY: 5},
    )
    for i in range(4):
        stable, _ = stabilizer.update("t1", PoseBehaviorLabel.LOOKING_AWAY)
        assert stable != PoseBehaviorLabel.LOOKING_AWAY  # not yet 5 frames
    stable, _ = stabilizer.update("t1", PoseBehaviorLabel.LOOKING_AWAY)
    assert stable == PoseBehaviorLabel.LOOKING_AWAY  # 5th consecutive frame
