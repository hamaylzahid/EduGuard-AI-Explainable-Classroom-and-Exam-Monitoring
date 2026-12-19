import numpy as np
import pytest
from unittest.mock import MagicMock

from backend.inference.schemas import BoundingBox, SessionMode
from backend.inference.tracking import PersonTracker, TrackedPerson
from backend.inference.object_detection import ObjectDetector, ObjectDetection
from backend.services.pose_primary_orchestrator import PosePrimarySessionOrchestrator
from backend.services.frame_annotation import annotate_canonical_frame


def test_cpu_pipeline_synthetic_execution_and_fps():
    mock_db = MagicMock()
    mock_tracker = MagicMock()
    mock_od = MagicMock()

    mock_person = TrackedPerson(
        track_id="1",
        bbox=BoundingBox(x1=50, y1=50, x2=150, y2=250),
        confidence=0.95,
        keypoints_xy=[(100.0, 100.0)] * 17,
    )
    mock_tracker.track.return_value = [mock_person]

    mock_od.detect.return_value = [
        ObjectDetection(
            object_class="book",
            confidence=0.90,
            bbox=BoundingBox(x1=80, y1=80, x2=120, y2=120),
        )
    ]

    orchestrator = PosePrimarySessionOrchestrator(
        db=mock_db,
        session_id="perf-session",
        tracker=mock_tracker,
        object_detector=mock_od,
        pose_interval=2,
        object_detection_interval=5,
        inference_max_dimension=768,
        db_batch_size=20,
    )

    import cv2
    frame = np.zeros((480, 640, 3), dtype="uint8")

    # Run 30 synthetic frames (equivalent to 1 second of 30fps video)
    canonical_states = []
    for i in range(30):
        video_ts = i / 30.0
        evidences = orchestrator.process_frame(frame, frame_index=i, video_timestamp=video_ts)
        c_state = orchestrator.last_canonical_frame
        assert c_state is not None
        canonical_states.append(c_state)

        # Verify annotation runs cleanly with canonical state
        out_frame = annotate_canonical_frame(cv2, frame, c_state)
        assert out_frame.shape == (480, 640, 3)

    orchestrator.finalize(final_timestamp=1.0)

    # 30 frames with pose_interval=2 -> pose run exactly 15 times (instead of 30)
    assert mock_tracker.track.call_count == 15
    # 30 frames with od_interval=5 -> OD run exactly 6 times (instead of 30)
    assert mock_od.detect.call_count == 6

    # Verify profiling metrics are captured
    metrics = canonical_states[-1].profiling_metrics
    assert "total_frame_ms" in metrics
    assert "tracking_ms" in metrics
    assert "behavior_processing_ms" in metrics
