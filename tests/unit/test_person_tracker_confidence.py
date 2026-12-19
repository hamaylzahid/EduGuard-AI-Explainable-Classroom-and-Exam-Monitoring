import numpy as np
from backend.inference.tracking import PersonTracker


class FakeTrackModel:
    def __init__(self):
        self.last_call_kwargs = None

    def track(self, **kwargs):
        self.last_call_kwargs = kwargs
        return []  # empty results are fine — we're only checking call kwargs


def test_default_person_confidence_not_passed_preserves_original_behavior():
    """Original behavior (before this fix) never passed `conf` at all —
    confirm that's preserved when person_confidence isn't set, so existing
    callers (backend/inference/pipeline.py etc.) are unaffected."""
    model = FakeTrackModel()
    tracker = PersonTracker(model)
    tracker.track(frame=np.zeros((64,64,3),dtype=np.uint8))
    assert "conf" not in model.last_call_kwargs


def test_explicit_person_confidence_is_passed_through():
    model = FakeTrackModel()
    tracker = PersonTracker(model, person_confidence=0.45)
    tracker.track(frame=np.zeros((64,64,3),dtype=np.uint8))
    assert model.last_call_kwargs["conf"] == 0.45
