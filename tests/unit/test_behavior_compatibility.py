import pytest
from backend.behavior.schema import (
    PRIMARY_BEHAVIORS,
    SECONDARY_BEHAVIORS,
    INCOMPATIBLE_PRIMARY_PAIRS,
    PoseBehaviorLabel,
)
from backend.behavior.extended_rules import resolve_canonical_behaviors, SecondaryBehaviors
from backend.services.frame_annotation import format_canonical_behavior


def test_writing_alone_produces_writing():
    primary, sec = resolve_canonical_behaviors("Writing", None)
    assert primary == "Writing"
    assert sec == []
    assert format_canonical_behavior("Writing") == "Writing"


def test_turning_around_alone_produces_turning_around():
    primary, sec = resolve_canonical_behaviors("Turning Around", None)
    assert primary == "Turning Around"
    assert sec == []
    assert format_canonical_behavior("Turning Around") == "Turning Around"

    # When secondary dict contains turning_around on a neutral or looking away state
    primary, sec = resolve_canonical_behaviors("Looking Away", {"turning_around": True})
    assert primary == "Turning Around"
    assert sec == []
    assert format_canonical_behavior("Looking Away", {"turning_around": True}) == "Turning Around"


def test_raising_hand_produces_raising_hand():
    primary, _ = resolve_canonical_behaviors("Focused", {"raising_hand": True})
    assert primary == "Raising Hand"
    assert format_canonical_behavior("Focused", {"raising_hand": True}) == "Raising Hand"

    # When student raises hand, it is the dominant behavior
    primary_w, _ = resolve_canonical_behaviors("Writing", {"raising_hand": True})
    assert primary_w == "Raising Hand"
    assert format_canonical_behavior("Writing", {"raising_hand": True}) == "Raising Hand"


def test_writing_with_conflicting_turning_around_suppresses_turning_around():
    # If a student is writing, turning around is incompatible and MUST NOT be combined
    primary, _ = resolve_canonical_behaviors("Writing", {"turning_around": True})
    assert primary == "Turning Around"
    assert format_canonical_behavior("Writing", {"turning_around": True}) == "Turning Around"


def test_focused_to_turning_around_to_writing_transition():
    # Frame 1: Focused
    p1, s1 = resolve_canonical_behaviors("Focused", None)
    label1 = format_canonical_behavior(p1, s1)
    assert label1 == "Focused"

    # Frame 2: Turns around (sustained yaw deviation)
    p2, s2 = resolve_canonical_behaviors("Looking Away", {"turning_around": True})
    label2 = format_canonical_behavior(p2, s2)
    assert label2 == "Turning Around"

    # Frame 3: Turns back to desk and starts writing
    # Stale turning_around is expired because writing evidence is active
    p3, s3 = resolve_canonical_behaviors("Writing", {"turning_around": False})
    label3 = format_canonical_behavior(p3, s3)
    assert label3 == "Writing"


def test_format_canonical_behavior_is_idempotent():
    # Calling format_canonical_behavior repeatedly on an already-formatted label
    label = format_canonical_behavior("Writing", {"raising_hand": True})
    assert label == "Raising Hand"

    # Second pass
    label_reformatted = format_canonical_behavior(label, {"raising_hand": True})
    assert label_reformatted == "Raising Hand"

    # Third pass
    label_reformatted_3 = format_canonical_behavior(label_reformatted, None)
    assert label_reformatted_3 == "Raising Hand"


def test_incompatible_primary_pairs_are_mutually_exclusive():
    for pair in INCOMPATIBLE_PRIMARY_PAIRS:
        p1, p2 = pair
        assert p1 in PRIMARY_BEHAVIORS
        assert p2 in PRIMARY_BEHAVIORS
        assert p1 not in SECONDARY_BEHAVIORS
        assert p2 not in SECONDARY_BEHAVIORS


def test_single_dominant_behavior_precedence():
    # Using Mobile Phone
    assert format_canonical_behavior("Focused", {"using_mobile_phone": True}) == "Using Mobile Phone"

    # Raising Hand
    assert format_canonical_behavior("Focused", {"raising_hand": True}) == "Raising Hand"

    # Using Laptop
    assert format_canonical_behavior("Focused", {"using_laptop": True}) == "Using Laptop"

    # Standing
    assert format_canonical_behavior("Focused", {"standing": True}) == "Standing"
