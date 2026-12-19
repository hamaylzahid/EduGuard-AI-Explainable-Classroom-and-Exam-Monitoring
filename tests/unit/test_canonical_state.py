import pytest
from backend.inference.schemas import BoundingBox
from backend.inference.canonical_state import CanonicalTrackState, CanonicalFrameState


def test_canonical_track_state_creation_and_serialization():
    bbox = BoundingBox(x1=10.0, y1=20.0, x2=100.0, y2=200.0)
    track = CanonicalTrackState(
        session_id="session-test-1",
        frame_index=15,
        video_time=0.5,
        student_id="Student-1",
        track_id="1",
        bounding_box=bbox,
        tracking_confidence=0.92,
        detection_confidence=0.88,
        active_behaviors="Raising Hand",
        stale_detection_flags={"pose_stale": False, "od_stale": True},
        risk_score=0.45,
        risk_level="MEDIUM",
        behavior_engine_version="v2.0-pose-primary-extended",
        policy_mode="CLASSROOM_MODE",
        secondary_behaviors={"raising_hand": True},
        detected_objects=["book", "pen"],
    )

    d = track.to_dict()
    assert d["session_id"] == "session-test-1"
    assert d["frame_index"] == 15
    assert d["active_behaviors"] == "Raising Hand"
    assert d["stale_detection_flags"]["od_stale"] is True
    assert d["bounding_box"] == {"x1": 10.0, "y1": 20.0, "x2": 100.0, "y2": 200.0}

    ws_dict = track.to_ws_track_dict()
    assert ws_dict["track_id"] == "1"
    assert ws_dict["behavior"] == "Raising Hand"
    assert ws_dict["risk_level"] == "MEDIUM"
    assert ws_dict["secondary"] == {"raising_hand": True}
    assert ws_dict["stale_flags"] == {"pose_stale": False, "od_stale": True}


def test_canonical_frame_state_to_ws_message():
    bbox = BoundingBox(x1=10.0, y1=20.0, x2=100.0, y2=200.0)
    track = CanonicalTrackState(
        session_id="session-test-1",
        frame_index=10,
        video_time=0.33,
        student_id="Student-2",
        track_id="2",
        bounding_box=bbox,
        tracking_confidence=0.95,
        detection_confidence=0.90,
        active_behaviors="Focused",
        stale_detection_flags={"pose_stale": False, "od_stale": False},
        risk_score=0.1,
        risk_level="LOW",
    )
    frame_state = CanonicalFrameState(
        session_id="session-test-1",
        frame_index=10,
        video_time=0.33,
        tracks=[track],
        profiling_metrics={"total_frame_ms": 15.2},
    )

    ws_msg = frame_state.to_ws_message()
    assert ws_msg["type"] == "frame_update"
    assert ws_msg["frame_index"] == 10
    assert ws_msg["video_ts"] == 0.33
    assert len(ws_msg["tracks"]) == 1
    assert ws_msg["tracks"][0]["track_id"] == "2"
    assert ws_msg["tracks"][0]["behavior"] == "Focused"
