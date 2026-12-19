import numpy as np

from backend.behavior.schema import PoseBehaviorLabel
from backend.services.frame_annotation import annotate_frame, encode_frame_to_base64_jpeg
from backend.inference.schemas import BoundingBox
from backend.risk.scorer import RiskLevel, RiskResult
from backend.inference.schemas import SessionMode


class FakeEvidence:
    def __init__(self, track_id, stable_label):
        self.track_id = track_id
        self.stable_label = stable_label


def make_frame():
    return np.zeros((200, 300, 3), dtype="uint8")


def test_annotate_frame_does_not_mutate_original():
    import cv2
    frame = make_frame()
    original_sum = int(frame.sum())
    evidences = [FakeEvidence("1", PoseBehaviorLabel.FOCUSED)]
    bboxes = {"1": BoundingBox(x1=10, y1=10, x2=50, y2=50)}
    annotate_frame(cv2, frame, evidences, bboxes, {})
    assert int(frame.sum()) == original_sum


def test_annotate_frame_draws_something_for_a_known_track():
    import cv2
    frame = make_frame()
    evidences = [FakeEvidence("1", PoseBehaviorLabel.WRITING)]
    bboxes = {"1": BoundingBox(x1=10, y1=10, x2=80, y2=80)}
    annotated = annotate_frame(cv2, frame, evidences, bboxes, {})
    assert int(annotated.sum()) > 0


def test_annotate_frame_skips_track_with_no_bbox():
    import cv2
    frame = make_frame()
    evidences = [FakeEvidence("missing-track", PoseBehaviorLabel.FOCUSED)]
    annotated = annotate_frame(cv2, frame, evidences, {}, {})
    assert int(annotated.sum()) == 0


def test_annotate_frame_draws_risk_border_for_high_risk():
    import cv2
    frame_no_risk = make_frame()
    frame_with_risk = make_frame()
    evidences = [FakeEvidence("1", PoseBehaviorLabel.LOOKING_AWAY)]
    bboxes = {"1": BoundingBox(x1=10, y1=10, x2=80, y2=80)}
    risk = RiskResult(track_id="1", level=RiskLevel.HIGH, score=0.8, reasons=[], mode=SessionMode.EXAM_MODE)

    annotated_plain = annotate_frame(cv2, frame_no_risk, evidences, bboxes, {})
    annotated_risky = annotate_frame(cv2, frame_with_risk, evidences, bboxes, {"1": risk})
    assert int(annotated_risky.sum()) > int(annotated_plain.sum())


def test_encode_frame_to_base64_jpeg_produces_valid_data_url():
    import cv2
    frame = make_frame()
    result = encode_frame_to_base64_jpeg(cv2, frame)
    assert result is not None
    assert result.startswith("data:image/jpeg;base64,")
    import base64
    raw = base64.b64decode(result.split(",", 1)[1])
    assert raw[:2] == b"\xff\xd8"  # real JPEG magic bytes


def test_encode_frame_handles_bad_input_gracefully():
    import cv2
    result = encode_frame_to_base64_jpeg(cv2, "not an image array")
    assert result is None


def test_display_label_smoother_suppresses_brief_flicker_in_rendered_pixels():
    """Direct regression test for the reported issue: annotated output
    video labels looked like they were 'changing by frames' even though
    evidence.stable_label is already temporally debounced upstream. This
    is a presentation-only fix — verifies it at the pixel level, not just
    the label string, since the actual complaint was about the rendered
    video."""
    import cv2
    from backend.services.frame_annotation import DisplayLabelSmoother

    def make_frame():
        return np.zeros((200, 300, 3), dtype="uint8")

    smoother = DisplayLabelSmoother(min_hold_seconds=1.5)
    bboxes = {"1": BoundingBox(x1=10, y1=10, x2=80, y2=80)}

    f0 = annotate_frame(cv2, make_frame(), [FakeEvidence("1", PoseBehaviorLabel.FOCUSED)], bboxes, {},
                         smoother=smoother, video_ts=0.0)
    # Real label flips, but not held long enough yet — rendered frame must
    # be pixel-identical to the previous one (still showing the old label).
    f1 = annotate_frame(cv2, make_frame(), [FakeEvidence("1", PoseBehaviorLabel.WRITING)], bboxes, {},
                         smoother=smoother, video_ts=0.5)
    assert (f1 == f0).all()

    # Same candidate held past min_hold_seconds — now it must actually commit.
    f2 = annotate_frame(cv2, make_frame(), [FakeEvidence("1", PoseBehaviorLabel.WRITING)], bboxes, {},
                         smoother=smoother, video_ts=2.0)
    assert not (f2 == f0).all()


def test_display_label_smoother_never_delays_the_risk_border():
    """The smoother must ONLY affect the cosmetic behavior-label/color —
    a genuine risk escalation must always be visible immediately, even
    while the behavior label above it is still mid-hold."""
    import cv2
    from backend.services.frame_annotation import DisplayLabelSmoother

    def make_frame():
        return np.zeros((200, 300, 3), dtype="uint8")

    smoother = DisplayLabelSmoother(min_hold_seconds=1.5)
    bboxes = {"1": BoundingBox(x1=10, y1=10, x2=80, y2=80)}
    risk = RiskResult(track_id="1", level=RiskLevel.HIGH, score=0.8, reasons=[], mode=SessionMode.EXAM_MODE)

    annotate_frame(cv2, make_frame(), [FakeEvidence("1", PoseBehaviorLabel.FOCUSED)], bboxes, {},
                    smoother=smoother, video_ts=0.0)
    # Behavior label just changed (mid-hold, not committed) AND risk just
    # became HIGH in the same frame — the risk border must appear now,
    # not wait for the unrelated label hold to finish.
    frame_no_risk = annotate_frame(cv2, make_frame(), [FakeEvidence("1", PoseBehaviorLabel.WRITING)], bboxes, {},
                                    smoother=smoother, video_ts=0.5)
    frame_with_risk = annotate_frame(cv2, make_frame(), [FakeEvidence("1", PoseBehaviorLabel.WRITING)], bboxes, {"1": risk},
                                      smoother=smoother, video_ts=0.5)
    assert int(frame_with_risk.sum()) > int(frame_no_risk.sum())


def test_format_canonical_behavior():
    from backend.services.frame_annotation import format_canonical_behavior

    # Single behaviors
    assert format_canonical_behavior("Writing") == "Writing"
    assert format_canonical_behavior("Focused") == "Focused"
    assert format_canonical_behavior("Looking_Away") == "Looking Away"
    assert format_canonical_behavior("insufficient_evidence") == "Insufficient Evidence"

    # Single dominant behaviors
    assert format_canonical_behavior("Writing", {"raising_hand": True}) == "Raising Hand"
    assert format_canonical_behavior("Looking Away", {"raising_hand": True}) == "Raising Hand"
    assert format_canonical_behavior("Writing", {"turning_around": True}) == "Turning Around"
    assert format_canonical_behavior("Focused", {"raising_hand": True}) == "Raising Hand"

    # Other extended behaviors
    assert format_canonical_behavior("Writing", {"using_mobile_phone": True}) == "Using Mobile Phone"
    assert format_canonical_behavior("Focused", {"using_laptop": True}) == "Using Laptop"
    assert format_canonical_behavior("Focused", {"earphones_present": True}) == "Earphones Present"
    assert format_canonical_behavior("insufficient_evidence", {"raising_hand": True}) == "Raising Hand"


def test_get_behavior_color_all_required_labels():
    from backend.services.frame_annotation import get_behavior_color, BEHAVIOR_COLORS_BGR

    required_labels = [
        "Focused",
        "Writing",
        "Looking Away",
        "Raising Hand",
        "Turning Around",
        "Reading",
        "Standing",
        "Sleeping",
        "Possible Peer Interaction",
        "Group Interaction",
        "Using Mobile Phone",
        "Using Laptop",
        "Using Earphones",
        "Insufficient Evidence",
    ]

    for label in required_labels:
        color = get_behavior_color(label)
        assert isinstance(color, tuple) and len(color) == 3
        # Ensure it has a distinct mapped color
        assert color in BEHAVIOR_COLORS_BGR.values()

    # Unknown label must NOT fall back to Focused (255, 200, 0)
    unknown_color = get_behavior_color("CompletelyUnknownLabel")
    assert unknown_color != BEHAVIOR_COLORS_BGR["Focused"]
    assert unknown_color == (200, 200, 200)


def test_annotate_frame_with_secondary_behaviors():
    import cv2
    frame = make_frame()
    evidences = [FakeEvidence("1", PoseBehaviorLabel.WRITING)]
    bboxes = {"1": BoundingBox(x1=10, y1=10, x2=80, y2=80)}
    secondary = {"1": {"raising_hand": True}}

    annotated = annotate_frame(cv2, frame, evidences, bboxes, {}, secondary_behaviors=secondary)
    assert int(annotated.sum()) > 0

