"""
SessionOrchestrator: the real glue between the (now real-weight-verified)
InferencePipeline and the temporal/risk/event engines, persisting closed
events to the database.

This is intentionally decoupled from HOW frames arrive (uploaded video vs.
webcam vs. RTSP) — see backend/inference/schemas.py SessionMode and the
video_timestamp discipline in spec §15. The caller (a video-file loop, or a
live-stream loop) is responsible for supplying frames + correct video-time
timestamps; this class does not read wall-clock time anywhere.
"""
from __future__ import annotations

import json
import logging
from typing import Callable, Iterable, Optional

from sqlalchemy.orm import Session as DBSession

from backend.config.settings import settings
from backend.database.models import AuditLog, RiskEvent, Track
from backend.inference.pipeline import InferencePipeline
from backend.inference.schemas import Observation, SessionMode
from backend.risk.scorer import score_pattern
from backend.temporal.analyzer import analyze_window
from backend.temporal.buffer import TemporalBuffer
from backend.temporal.events import BehaviorEvent, EventEngine

logger = logging.getLogger("eduguard.services.orchestrator")


class SessionOrchestrator:
    def __init__(
        self,
        db: DBSession,
        session_id: str,
        pipeline: InferencePipeline,
        mode: SessionMode,
        crop_fn: Callable,
    ):
        self.db = db
        self.session_id = session_id
        self.pipeline = pipeline
        self.mode = mode
        self.crop_fn = crop_fn

        self.buffer = TemporalBuffer(window_seconds=settings.temporal_buffer_seconds)
        self.event_engine = EventEngine(
            cooldown_seconds=settings.event_cooldown_seconds,
            dedup_gap_seconds=settings.event_dedup_gap_seconds,
        )
        self._known_tracks: set[str] = set()

    def _ensure_track_row(self, obs: Observation) -> None:
        if obs.track_id in self._known_tracks:
            return
        existing = self.db.query(Track).filter(
            Track.session_id == self.session_id, Track.track_label == f"Track-{obs.track_id}"
        ).first()
        if existing is None:
            self.db.add(Track(
                session_id=self.session_id,
                track_label=f"Student-{obs.track_id}",  # anonymous, per spec §29
                identity_state=obs.identity_state if isinstance(obs.identity_state, str) else obs.identity_state.value,
                first_seen_video_ts=obs.timestamp,
                last_seen_video_ts=obs.timestamp,
            ))
            # Must commit here, not just add(): this session is
            # autoflush=False, so a Track add that never coincides with a
            # later event's commit would stay pending and invisible to any
            # other query. Confirmed as a real (previously latent) bug via
            # an integration test on the pose-primary orchestrator, which
            # shares this exact pattern.
            self.db.commit()
        self._known_tracks.add(obs.track_id)

    def _persist_event(self, event: BehaviorEvent) -> None:
        track = self.db.query(Track).filter(Track.session_id == self.session_id,
                                           Track.track_label == f"Student-{event.track_id}").one()
        row = RiskEvent(
            session_id=self.session_id,
            track_id=track.id,
            start_video_ts=event.start_time,
            end_video_ts=event.end_time,
            risk_level=event.risk_level.value,
            peak_score=event.peak_score,
            ai_reasons_json=json.dumps(event.reasons),
            status="CLOSED",
        )
        self.db.add(row)
        self.db.add(AuditLog(
            session_id=self.session_id,
            event_id=None,  # row.id not available until flush; acceptable for an audit note
            actor_id=None,
            action="AI_EVENT_CREATED",
            details_json=json.dumps({
                "track_id": event.track_id, "risk_level": event.risk_level.value,
                "peak_score": event.peak_score, "duration_seconds": event.duration_seconds,
            }),
        ))
        self.db.commit()
        logger.info("Persisted event track=%s level=%s score=%.2f", event.track_id, event.risk_level.value, event.peak_score)

    def process_frame(self, frame, frame_index: int, video_timestamp: float) -> list[Observation]:
        observations = self.pipeline.process_frame(
            frame=frame,
            session_id=self.session_id,
            frame_index=frame_index,
            video_timestamp=video_timestamp,
            mode=self.mode,
            crop_fn=self.crop_fn,
        )

        for obs in observations:
            self._ensure_track_row(obs)
            self.buffer.ingest(obs)

        for track_id in self.buffer.active_track_ids():
            window = self.buffer.get_window(track_id)
            if window is None:
                continue
            pattern = analyze_window(
                window,
                min_persistence_seconds=settings.temporal_min_persistence_seconds,
                min_occurrences=settings.temporal_min_occurrences,
            )
            risk = score_pattern(
                pattern, self.mode,
                threshold_medium=settings.risk_threshold_medium,
                threshold_high=settings.risk_threshold_high,
                threshold_critical=settings.risk_threshold_critical,
            )
            objects = pattern.object_classes_seen
            dominant_behavior_str: Optional[str] = None
            if pattern.dominant_behavior is not None:
                # pattern.dominant_behavior may already be a plain str here
                # (Observation.Config.use_enum_values=True coerces enum
                # fields to str on validation) or a BehaviorLabel enum
                # member if constructed directly — handle both rather than
                # assuming .value always exists.
                dominant_behavior_str = getattr(pattern.dominant_behavior, "value", pattern.dominant_behavior)
            self.event_engine.ingest(
                risk, timestamp=video_timestamp,
                dominant_behavior=dominant_behavior_str,
                objects=objects,
            )
            self.event_engine.close_stale(track_id, current_timestamp=video_timestamp)

        # persist any events that closed this frame
        while self.event_engine.closed_events:
            self._persist_event(self.event_engine.closed_events.pop(0))

        return observations

    def finalize(self, final_timestamp: float) -> None:
        """Call after the last frame to force-close any still-open events."""
        for track_id in list(self.buffer.active_track_ids()):
            self.event_engine.force_close(track_id)
        while self.event_engine.closed_events:
            self._persist_event(self.event_engine.closed_events.pop(0))
