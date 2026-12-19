import numpy as np
import pytest
from unittest.mock import MagicMock

from backend.inference.schemas import BoundingBox, SessionMode
from backend.inference.tracking import PersonTracker, TrackedPerson
from backend.inference.object_detection import ObjectDetector, ObjectDetection
from backend.services.pose_primary_orchestrator import PosePrimarySessionOrchestrator


def test_person_tracker_coordinate_rescaling():
    mock_model = MagicMock()
    # Mock result with bbox [20, 30, 100, 150] on 200x200 scaled frame
    mock_box = MagicMock()
    mock_box.xyxy.detach().cpu().tolist.return_value = [[20.0, 30.0, 100.0, 150.0]]
    mock_box.conf.detach().cpu().tolist.return_value = [0.9]
    mock_box.id.detach().cpu().tolist.return_value = [1.0]

    mock_result = MagicMock()
    mock_result.boxes = mock_box
    mock_result.keypoints = None
    mock_model.track.return_value = [mock_result]

    tracker = PersonTracker(mock_model)
    # Original frame is 1000x1000
    orig_frame = np.zeros((1000, 1000, 3), dtype="uint8")

    # With max_dimension=500, scale is 0.5 (scale_x = 2.0, scale_y = 2.0)
    results = tracker.track(orig_frame, max_dimension=500)

    assert len(results) == 1
    p = results[0]
    # Coordinates must be scaled back to original frame space
    assert p.bbox.x1 == pytest.approx(40.0, abs=1.0)
    assert p.bbox.y1 == pytest.approx(60.0, abs=1.0)
    assert p.bbox.x2 == pytest.approx(200.0, abs=1.0)
    assert p.bbox.y2 == pytest.approx(300.0, abs=1.0)


def test_object_detector_coordinate_rescaling():
    mock_model = MagicMock()
    mock_box = MagicMock()
    mock_box.xyxy.detach().cpu().tolist.return_value = [[10.0, 15.0, 50.0, 60.0]]
    mock_box.conf.detach().cpu().tolist.return_value = [0.85]
    mock_box.cls.detach().cpu().tolist.return_value = [0]

    mock_result = MagicMock()
    mock_result.boxes = mock_box
    mock_result.names = {0: "cell phone"}
    mock_model.predict.return_value = [mock_result]

    detector = ObjectDetector(mock_model)
    orig_frame = np.zeros((1000, 1000, 3), dtype="uint8")

    # With max_dimension=500, scale is 0.5 (scale_x = 2.0, scale_y = 2.0)
    results = detector.detect(orig_frame, max_dimension=500)

    assert len(results) == 1
    obj = results[0]
    assert obj.object_class == "mobile_phone"
    assert obj.bbox.x1 == pytest.approx(20.0, abs=1.0)
    assert obj.bbox.y1 == pytest.approx(30.0, abs=1.0)
    assert obj.bbox.x2 == pytest.approx(100.0, abs=1.0)
    assert obj.bbox.y2 == pytest.approx(120.0, abs=1.0)


def test_model_scheduling_in_orchestrator():
    mock_db = MagicMock()
    mock_tracker = MagicMock()
    mock_od = MagicMock()

    # Tracker returns 1 person
    mock_person = TrackedPerson(
        track_id="1",
        bbox=BoundingBox(x1=50, y1=50, x2=150, y2=250),
        confidence=0.9,
        keypoints_xy=[(100.0, 100.0)] * 17,
    )
    mock_tracker.track.return_value = [mock_person]

    # OD returns 1 phone
    mock_od.detect.return_value = [
        ObjectDetection(
            object_class="mobile_phone",
            confidence=0.88,
            bbox=BoundingBox(x1=90, y1=90, x2=110, y2=110),
        )
    ]

    orchestrator = PosePrimarySessionOrchestrator(
        db=mock_db,
        session_id="sched-test",
        tracker=mock_tracker,
        object_detector=mock_od,
        pose_interval=2,
        object_detection_interval=5,
        db_batch_size=50,
    )

    orchestrator._confirmed_stable_ids.add("1")  # isolate scheduling from identity warmup
    orchestrator.snapshot_fn = lambda *args: None
    frame = np.zeros((300, 300, 3), dtype="uint8")

    # Frame 0: Both tracker and OD should run
    orchestrator.process_frame(frame, frame_index=0, video_timestamp=0.0)
    assert mock_tracker.track.call_count == 1
    assert mock_od.detect.call_count == 1
    assert orchestrator.last_canonical_frame.tracks[0].stale_detection_flags == {"pose_stale": False, "od_stale": False}

    # Frame 1: Both should be skipped (pose run on even frames, OD on %5==0)
    orchestrator.process_frame(frame, frame_index=1, video_timestamp=0.04)
    assert mock_tracker.track.call_count == 1  # Not called again
    assert mock_od.detect.call_count == 1      # Not called again
    # Detection should be propagated with stale flags
    assert orchestrator.last_canonical_frame.tracks[0].stale_detection_flags == {"pose_stale": True, "od_stale": True}
    assert len(orchestrator.last_canonical_frame.tracks) == 1

    # Frame 2: Pose should run, OD should remain skipped
    orchestrator.process_frame(frame, frame_index=2, video_timestamp=0.08)
    assert mock_tracker.track.call_count == 2
    assert mock_od.detect.call_count == 1
    assert orchestrator.last_canonical_frame.tracks[0].stale_detection_flags == {"pose_stale": False, "od_stale": True}

    orchestrator.process_frame(frame, frame_index=3, video_timestamp=0.12)
    orchestrator.process_frame(frame, frame_index=4, video_timestamp=0.16)

    # Frame 5: Pose skipped (odd), OD should run
    orchestrator.process_frame(frame, frame_index=5, video_timestamp=0.20)
    assert mock_tracker.track.call_count == 3  # called at frame 0, 2, 4
    assert mock_od.detect.call_count == 2      # called at frame 0, 5
    assert orchestrator.last_canonical_frame.tracks[0].stale_detection_flags == {"pose_stale": True, "od_stale": False}
