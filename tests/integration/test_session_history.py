import os
import uuid
import datetime as dt
os.environ.setdefault("DATABASE_URL", f"sqlite:///./data/test_history_{uuid.uuid4().hex[:8]}.db")

import pytest
from backend.database.models import Base, MonitoringSession, Track, RiskEvent, User
from backend.database.session import SessionLocal, engine, init_db
from backend.api.session_routes import list_session_history


@pytest.fixture(autouse=True)
def setup_db():
    init_db()
    yield


def test_session_history_completed_and_failed_lifecycle():
    db = SessionLocal()
    try:
        # Create test teacher user
        teacher = User(
            id=str(uuid.uuid4()),
            email=f"teacher_{uuid.uuid4().hex[:6]}@example.com",
            hashed_password="hashed_pass_test",
            full_name="Teacher Tester",
        )
        db.add(teacher)
        db.commit()

        # 1. Completed session with tracks and duration
        session1 = MonitoringSession(
            id=str(uuid.uuid4()),
            teacher_id=teacher.id,
            mode="CLASSROOM_MODE",
            source_type="UPLOADED_VIDEO",
            source_reference="./data/uploads/sample1.mp4",
            status="COMPLETED",
            frames_processed=150,
            started_at=dt.datetime.utcnow() - dt.timedelta(seconds=60),
            ended_at=dt.datetime.utcnow(),
        )
        db.add(session1)
        db.commit()

        track1 = Track(
            session_id=session1.id,
            track_label="Student-1",
            first_seen_video_ts=0.0,
            last_seen_video_ts=10.0,
            latest_risk_level="LOW",
            behavior_counts_json='{"Focused": 150}',
            role="STUDENT",
        )
        db.add(track1)
        db.commit()

        # 2. Failed session
        session2 = MonitoringSession(
            id=str(uuid.uuid4()),
            teacher_id=teacher.id,
            mode="EXAM_MODE",
            source_type="WEBCAM",
            status="FAILED",
            frames_processed=10,
            started_at=dt.datetime.utcnow() - dt.timedelta(seconds=120),
            ended_at=dt.datetime.utcnow() - dt.timedelta(seconds=110),
        )
        db.add(session2)
        db.commit()

        # Query list_session_history
        history_items = list_session_history(db=db, current_user=teacher)
        assert len(history_items) == 2

        # Check item 1 (session1)
        item1 = next(item for item in history_items if item.id == session1.id)
        assert item1.status == "COMPLETED"
        assert item1.mode == "CLASSROOM_MODE"
        assert item1.student_count == 1
        assert item1.duration_seconds == 10.0
        assert item1.ended_at is not None

        # Check item 2 (session2)
        item2 = next(item for item in history_items if item.id == session2.id)
        assert item2.status == "FAILED"
        assert item2.mode == "EXAM_MODE"
        assert item2.ended_at is not None

    finally:
        db.close()
