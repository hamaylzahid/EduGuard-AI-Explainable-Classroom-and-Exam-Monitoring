"""
PosePrimarySessionOrchestrator: the Pose-primary equivalent of
backend/services/orchestrator.py — kept as a SEPARATE class rather than
modifying the existing one, per your instruction not to rebuild verified
components. Reuses backend.temporal.events.EventEngine and
backend.database.models.RiskEvent completely unchanged (both are already
generic enough for this).
"""
from __future__ import annotations

import json
import math
import logging
from copy import deepcopy
from dataclasses import replace
from typing import Callable, Optional

from sqlalchemy.orm import Session as DBSession

import json as _json

from backend.behavior.pose_primary import PosePrimaryBehaviorEngine
from backend.behavior.schema import PosePrimaryConfig
from backend.behavior.temporal_risk import PoseTemporalRiskTracker
from backend.behavior.extended_rules import ExtendedBehaviorEngine, ExtendedRuleConfig
from backend.config.settings import settings
from backend.database.models import AuditLog, Evidence, RiskEvent, Track, BehaviorObservation, StateSnapshot
from backend.inference.association import associate_objects_to_persons
from backend.inference.identity_resolver import TrackIdentityResolver
from backend.inference.object_detection import ObjectDetector
from backend.inference.schemas import SessionMode, BoundingBox
from backend.inference.tracking import PersonTracker
from backend.temporal.events import BehaviorEvent, EventEngine

import time
from backend.inference.canonical_state import CanonicalFrameState, CanonicalTrackState
from backend.services.frame_annotation import format_canonical_behavior


logger = logging.getLogger(__name__)


class PosePrimarySessionOrchestrator:
    def __init__(
        self,
        db: DBSession,
        session_id: str,
        tracker: PersonTracker,
        mode: SessionMode = SessionMode.CLASSROOM_MODE,
        engine: Optional[PosePrimaryBehaviorEngine] = None,
        risk_tracker: Optional[PoseTemporalRiskTracker] = None,
        classifier=None,  # optional BehaviorClassifier for supplementary CBA logging only
        object_detector: Optional[ObjectDetector] = None,  # optional — enables exam-mode object evidence
        crop_fn: Optional[Callable] = None,
        rag_generate_fn: Optional[Callable[[RiskEvent], str]] = None,  # optional hook, see backend/api/rag_routes.py pattern
        on_frame_processed: Optional[Callable[[int, float, list], None]] = None,  # (frame_index, video_ts, evidences)
        on_canonical_frame: Optional[Callable[[CanonicalFrameState], None]] = None,  # (canonical_frame_state)
        on_event_persisted: Optional[Callable[[RiskEvent], None]] = None,  # fired after an event (+ its RAG text) is committed
        snapshot_fn: Optional[Callable[[object, BehaviorEvent, dict], Optional[str]]] = None,  # (frame, event, last_frame_bboxes) -> saved path or None
        pose_interval: Optional[int] = None,
        object_detection_interval: Optional[int] = None,
        inference_max_dimension: Optional[int] = None,
        enable_half_precision: Optional[bool] = None,
        db_batch_size: Optional[int] = None,
    ):
        self.db = db
        self.session_id = session_id
        self.tracker = tracker
        self.mode = mode
        self.engine = engine or PosePrimaryBehaviorEngine(PosePrimaryConfig(**settings.pose_behavior))
        # ADDITIVE ONLY — never touches self.engine's Focused/Writing/
        # Looking_Away decision logic or its per-track state.
        extended_config = dict(settings.extended_behavior)
        extended_config["primary_yaw_threshold_deg"] = self.engine.config.yaw_threshold_deg
        self.extended_engine = ExtendedBehaviorEngine(ExtendedRuleConfig(**extended_config))
        self.risk_tracker = risk_tracker or PoseTemporalRiskTracker(
            window_seconds=settings.temporal_buffer_seconds,
            min_persistence_seconds=settings.temporal_min_persistence_seconds,
            min_occurrences=settings.temporal_min_occurrences,
            threshold_medium=settings.risk_threshold_medium,
            threshold_high=settings.risk_threshold_high,
            threshold_critical=settings.risk_threshold_critical,
        )
        self.classifier = classifier
        self.object_detector = object_detector
        self.crop_fn = crop_fn
        self.rag_generate_fn = rag_generate_fn
        self.on_frame_processed = on_frame_processed
        self.on_canonical_frame = on_canonical_frame
        self.on_event_persisted = on_event_persisted
        self.snapshot_fn = snapshot_fn or self._save_snapshot
        self._persisted_events = {}
        self._cached_evidence = {}
        self._cached_secondary = {}

        # CPU Performance & Scheduling settings
        self.pose_interval = max(1, pose_interval if pose_interval is not None else settings.pose_interval)
        self.object_detection_interval = max(1, object_detection_interval if object_detection_interval is not None else settings.object_detection_interval)
        self.live_eye_estimator = None  # set by the live camera only
        self.live_instant = None  # per-frame label classifier, set by the live camera only (services/live_instant.py)
        self.last_live_instant: dict = {}  # stable track id -> latest per-frame InstantResult (live only)
        self.last_live_debug: dict = {}    # stable track id -> raw numbers behind the label (live debug readout)
        self.od_hold_seconds = 1.5         # how long the last object detection is reused between detector runs (live raises it)
        self.identity_min_frames = settings.identity_min_confirmation_frames   # live lowers it (slow analysis rate)
        # A new identity must also be seen for this many seconds of video time (3 frames is only 0.1 s at 30 fps, which
        # lets a ghost/duplicate box become a "student"). Live keeps its own, shorter value (see live_tuning).
        self.identity_min_seconds = settings.identity_min_confirmation_seconds
        # A student unseen for longer than this restarts their evidence. Live scales it with the real analysis rate:
        # at 1-3 s per analysed frame a fixed 1.5 s reset every student on every frame, so none was ever confirmed.
        self.stale_gap_seconds = 1.5
        self._pending_first_ts: dict[str, float] = {}
        self.inference_max_dimension = inference_max_dimension if inference_max_dimension is not None else settings.inference_max_dimension
        self.enable_half_precision = enable_half_precision if enable_half_precision is not None else settings.enable_half_precision
        self.db_batch_size = max(1, db_batch_size if db_batch_size is not None else settings.db_batch_size)

        # Scheduling cache / temporal interpolation state
        self._last_tracked_people = []
        self._previous_tracked_people = []
        self._last_detected_objects = []
        self._last_od_frame_index = -1
        self._last_pose_frame_index = -1
        self._last_pose_timestamp = None
        self._last_od_timestamp = None

        # Database snapshot write buffer
        self._snapshot_buffer: list[StateSnapshot] = []

        # Canonical per-frame state output
        self.last_canonical_frame: Optional[CanonicalFrameState] = None

        # Stitches short-lived ByteTrack ID switches
        self.identity_resolver = TrackIdentityResolver(
            grace_period_seconds=settings.identity_grace_period_seconds,
            max_center_distance_ratio=settings.identity_match_distance_ratio,
        )
        self.event_engine = EventEngine(
            cooldown_seconds=settings.event_cooldown_seconds,
            dedup_gap_seconds=settings.event_dedup_gap_seconds,
        )
        self._known_tracks: set[str] = set()
        self._track_rows: dict[str, Track] = {}
        self._last_recorded_behavior: dict[str, str] = {}
        self._pending_confirmation: dict[str, int] = {}
        self._confirmed_stable_ids: set = set()

        self.last_frame_bboxes: dict = {}
        self.last_frame_risk: dict = {}
        self.last_frame_secondary: dict = {}

    def _save_snapshot(self, frame, event, bboxes):
        import cv2
        from backend.services.evidence_capture import save_event_snapshot
        return save_event_snapshot(cv2, frame, event, bboxes,
                                   settings.evidence_dir, self.session_id)

    def _flush_snapshot_buffer(self) -> None:
        if not self._snapshot_buffer:
            return
        try:
            self.db.add_all(self._snapshot_buffer)
            self.db.commit()
            self._snapshot_buffer.clear()
        except Exception as exc:
            logger.warning("Snapshot buffer commit failed: %s", exc)
            self.db.rollback()
            raise

    def _confirm_identity(self, stable_id: str, timestamp: Optional[float] = None) -> bool:
        if stable_id in self._confirmed_stable_ids:
            return True
        count = self._pending_confirmation.get(stable_id, 0) + 1
        first = self._pending_first_ts.setdefault(stable_id, timestamp if timestamp is not None else 0.0)
        long_enough = timestamp is None or (timestamp - first) >= self.identity_min_seconds
        if count >= self.identity_min_frames and long_enough:
            self._confirmed_stable_ids.add(stable_id)
            self._pending_confirmation.pop(stable_id, None)
            self._pending_first_ts.pop(stable_id, None)
            return True
        self._pending_confirmation[stable_id] = count
        return False

    @staticmethod
    def _head_point(p):
        kp, kc = getattr(p, "keypoints_xy", None), getattr(p, "keypoints_confidence", None)
        if not kp or not kc or len(kp) < 7 or len(kc) < 7:
            return None
        if kc[0] >= 0.4:
            return (float(kp[0][0]), float(kp[0][1]))
        if kc[5] >= 0.4 and kc[6] >= 0.4:
            return ((kp[5][0] + kp[6][0]) / 2.0, (kp[5][1] + kp[6][1]) / 2.0)
        return None

    @staticmethod
    def _drop_duplicate_people(people):
        """The pose model sometimes returns two boxes for one person (a ghost on a shoulder, a half-body copy). Each
        gets its own ByteTrack id and would become an extra "student". Keep the most confident box of any pair that
        overlaps heavily (IoU > 0.55, or the smaller box almost fully inside the larger one)."""
        if not people or len(people) < 2:
            return people
        kept = []
        for p in sorted(people, key=lambda x: -float(getattr(x, "confidence", 0.0) or 0.0)):
            b = p.bbox
            area = max(1e-6, (b.x2 - b.x1) * (b.y2 - b.y1))
            dup = False
            for k in kept:
                c = k.bbox
                ix = max(0.0, min(b.x2, c.x2) - max(b.x1, c.x1))
                iy = max(0.0, min(b.y2, c.y2) - max(b.y1, c.y1))
                inter = ix * iy
                if inter <= 0:
                    continue
                carea = max(1e-6, (c.x2 - c.x1) * (c.y2 - c.y1))
                if inter / (area + carea - inter) > 0.4 or inter / min(area, carea) > 0.7:
                    dup = True
                    break
                # Same head position = same person, even when the two boxes differ a lot in size.
                hp, hk = PosePrimarySessionOrchestrator._head_point(p), PosePrimarySessionOrchestrator._head_point(k)
                if hp is not None and hk is not None:
                    ref = max(20.0, 0.35 * min(b.x2 - b.x1, c.x2 - c.x1))
                    if math.hypot(hp[0] - hk[0], hp[1] - hk[1]) < ref:
                        dup = True
                        break
            if not dup:
                kept.append(p)
        return kept

    def _ensure_track_row(self, track_id: str, timestamp: float) -> Track:
        if track_id in self._known_tracks:
            return self._track_rows[track_id]
        row = Track(
            session_id=self.session_id,
            track_label=f"Student-{track_id}",
            identity_state="UNKNOWN",
            first_seen_video_ts=timestamp,
            last_seen_video_ts=timestamp,
        )
        self.db.add(row)
        self.db.commit()
        self.db.refresh(row)
        self._known_tracks.add(track_id)
        self._track_rows[track_id] = row
        return row

    def _record_behavior_observation(self, track_row: Track, track_id: str, label, timestamp: float, risk_level=None) -> None:
        label_str = label.value if hasattr(label, "value") else str(label)
        try:
            counts = _json.loads(track_row.behavior_counts_json) if track_row.behavior_counts_json else {}
            if not isinstance(counts, dict):
                counts = {}
        except (ValueError, TypeError):
            counts = {}
        counts[label_str] = counts.get(label_str, 0) + 1
        track_row.behavior_counts_json = _json.dumps(counts)
        track_row.last_behavior = label_str
        track_row.last_seen_video_ts = timestamp
        if risk_level is not None:
            track_row.latest_risk_level = risk_level.value if hasattr(risk_level, "value") else str(risk_level)

        if self._last_recorded_behavior.get(track_id) != label_str:
            self.db.add(BehaviorObservation(
                session_id=self.session_id, track_id=track_id,
                video_ts=timestamp, behavior=label_str,
            ))
            self._last_recorded_behavior[track_id] = label_str

    def _persist_event(self, event: BehaviorEvent, frame=None) -> None:
        if event.track_id not in self._confirmed_stable_ids:
            logger.debug(
                "Dropping event for unconfirmed stable_id=%s (never reached identity_min_confirmation_frames=%d)",
                event.track_id, settings.identity_min_confirmation_frames,
            )
            return
        existing = self._persisted_events.get(event.event_id)
        if existing is not None:
            existing.end_video_ts = event.end_time
            existing.peak_score = event.peak_score
            existing.risk_level = event.risk_level.value
            existing.status = event.status
            existing.ai_reasons_json = json.dumps([f"Mode: {self.mode.value}", "[pose-primary]"] + event.reasons)
            self.db.commit()
            if event.status == "CLOSED":
                self._persisted_events.pop(event.event_id, None)
            return
        # Only an actual triggering frame may create a snapshot/event.
        if frame is None:
            return
        row = RiskEvent(
            session_id=self.session_id,
            track_id=self._track_rows[event.track_id].id,
            start_video_ts=event.start_time,
            end_video_ts=event.end_time,
            risk_level=event.risk_level.value,
            peak_score=event.peak_score,
            ai_reasons_json=json.dumps([f"Mode: {self.mode.value}", "[pose-primary]"] + event.reasons),
            status=event.status,
        )
        self.db.add(row)
        self.db.add(AuditLog(
            session_id=self.session_id, event_id=None, actor_id=None,
            action="AI_EVENT_CREATED_POSE_PRIMARY",
            details_json=json.dumps({
                "track_id": event.track_id, "risk_level": event.risk_level.value,
                "peak_score": event.peak_score, "duration_seconds": event.duration_seconds,
                "mode": self.mode.value,
            }),
        ))
        self.db.commit()
        self.db.refresh(row)
        self._persisted_events[event.event_id] = row
        logger.info("Persisted pose-primary event track=%s level=%s score=%.2f mode=%s",
                    event.track_id, event.risk_level.value, event.peak_score, self.mode.value)

        if self.snapshot_fn is not None and frame is not None:
            try:
                snapshot_path = self.snapshot_fn(frame, event, dict(self.last_frame_bboxes))
                if snapshot_path:
                    self.db.add(Evidence(event_id=row.id, snapshot_path=snapshot_path, clip_status="READY"))
                    self.db.commit()
                    self.db.expire(row, ["evidence"])
            except Exception as exc:
                logger.warning("Evidence snapshot hook failed for event %s: %s", row.id, exc)

        # The initial alert must not wait for remote explanation providers.
        from backend.rag.deterministic import build_deterministic_explanation
        from backend.risk.scorer import RiskResult
        row.rag_explanation = build_deterministic_explanation(
            RiskResult(event.track_id, event.risk_level, event.peak_score, event.reasons, self.mode),
            status="DETERMINISTIC",
        )
        self.db.commit()
        if self.on_event_persisted is not None:
            try:
                self.on_event_persisted(row)
            except Exception as exc:
                logger.warning("on_event_persisted callback failed for event %s: %s", row.id, exc)

        if self.rag_generate_fn is not None:
            try:
                explanation = self.rag_generate_fn(row)
                if explanation:
                    row.rag_explanation = explanation
                    self.db.commit()
            except Exception as exc:
                logger.warning("RAG explanation generation failed for event %s: %s", row.id, exc)


    def process_frame(self, frame, frame_index: int, video_timestamp: float, device: str = "cpu"):
        t_frame_start = time.perf_counter()
        metrics: dict[str, float] = {}

        # -------------------------------------------------------------------
        # 1. POSE MODEL SCHEDULING (Run every pose_interval frames or frame 0)
        # -------------------------------------------------------------------
        run_pose = (frame_index == 0) or (frame_index % self.pose_interval == 0) or (not self._last_tracked_people) or (self._last_pose_timestamp is not None and video_timestamp - self._last_pose_timestamp > 1.5)
        t0 = time.perf_counter()
        if run_pose:
            self._previous_tracked_people = self._last_tracked_people
            tracked_people = self.tracker.track(
                frame,
                device=device,
                max_dimension=self.inference_max_dimension,
                half=self.enable_half_precision,
            )
            tracked_people = self._drop_duplicate_people(tracked_people)
            self._last_tracked_people = tracked_people
            self._last_pose_frame_index = frame_index
            self._last_pose_timestamp = video_timestamp
            pose_stale = False
            metrics["pose_inference_ms"] = (time.perf_counter() - t0) * 1000.0
        else:
            tracked_people = self._predict_tracked_people(video_timestamp)
            pose_stale = True
            metrics["pose_inference_ms"] = 0.0

        evidences = []
        self.last_frame_bboxes = {}
        self.last_frame_risk = {}
        self.last_frame_secondary = {}

        # -------------------------------------------------------------------
        # 2. TRACK IDENTITY RESOLUTION
        # -------------------------------------------------------------------
        t0 = time.perf_counter()
        raw_to_stable = {}
        self.identity_resolver.begin_frame([tp.track_id for tp in tracked_people], video_timestamp)
        for tp in tracked_people:
            raw_to_stable[tp.track_id] = self.identity_resolver.resolve(
                tp.track_id, tp.bbox, video_timestamp, frame_index=frame_index
            )
        self.identity_resolver.end_frame(video_timestamp)
        metrics["tracking_ms"] = (time.perf_counter() - t0) * 1000.0

        # -------------------------------------------------------------------
        # 3. OBJECT DETECTION SCHEDULING (Run every object_detection_interval)
        # -------------------------------------------------------------------
        t0 = time.perf_counter()
        run_od = (self.object_detector is not None) and (
            (frame_index == 0) or (frame_index % self.object_detection_interval == 0)
        )
        if run_od:
            if hasattr(self.object_detector, "set_hand_regions"):   # live: look again around each hand for a phone
                try:
                    from backend.services.live_tuning import hand_regions
                    self.object_detector.set_hand_regions(hand_regions(tracked_people))
                except Exception:  # noqa: BLE001
                    pass
            detected_objects = self.object_detector.detect(
                frame,
                device=device,
                max_dimension=self.inference_max_dimension,
                half=self.enable_half_precision,
            )
            self._last_detected_objects = detected_objects
            self._last_od_frame_index = frame_index
            self._last_od_timestamp = video_timestamp
            od_stale = False
            metrics["object_inference_ms"] = (time.perf_counter() - t0) * 1000.0
        else:
            # Grace period check (keep for up to 3x interval or 1.5s)
            if self._last_od_frame_index >= 0 and (frame_index - self._last_od_frame_index) <= (self.object_detection_interval * 3) and self._last_od_timestamp is not None and video_timestamp - self._last_od_timestamp <= self.od_hold_seconds:
                detected_objects = self._last_detected_objects
                od_stale = True
            else:
                detected_objects = []
                od_stale = False
            metrics["object_inference_ms"] = 0.0

        t0 = time.perf_counter()
        associations = associate_objects_to_persons(
            detected_objects,
            {raw_to_stable[tp.track_id]: tp.bbox for tp in tracked_people},
            max_distance_px=settings.association_max_distance_px,
        ) if detected_objects else {raw_to_stable[tp.track_id]: [] for tp in tracked_people}
        metrics["association_ms"] = (time.perf_counter() - t0) * 1000.0

        interaction_context = {}
        canonical_tracks = []
        t0 = time.perf_counter()
        visible_ids = set(raw_to_stable.values())
        if run_pose:
            for tid in set(self._cached_evidence) - visible_ids:
                self.engine.reset(tid)
                self.extended_engine.reset(tid)
                self._cached_evidence.pop(tid, None)
                self._cached_secondary.pop(tid, None)
                self._pending_confirmation.pop(tid, None)
                self._pending_first_ts.pop(tid, None)
                self.last_live_instant.pop(tid, None)
                self.last_live_debug.pop(tid, None)
                if self.live_instant is not None:
                    self.live_instant.reset(tid)

        # Close expired events before extending any new observation.
        for event in list(self.event_engine.active_events()):
            self.event_engine.close_stale(event.track_id, video_timestamp)

        prepared = []
        for tp in tracked_people:
            stable_id = raw_to_stable[tp.track_id]
            self.last_frame_bboxes[stable_id] = tp.bbox
            kp_conf = getattr(tp, "keypoints_confidence", None)
            cba_label, cba_conf = None, None
            fresh_pose = run_pose or stable_id not in self._cached_evidence
            # Feed the latest tracked/predicted pose to the behavior engine on
            # every video frame.  Detector scheduling controls expensive model
            # execution; it must not stretch persistence windows in wall-clock
            # time (for example, Turning Around previously confirmed promptly
            # when the pose model ran every frame).
            if fresh_pose:
                previous = self._cached_evidence.get(stable_id)
                if previous is not None and video_timestamp - previous.timestamp > self.stale_gap_seconds:
                    self.engine.reset(stable_id)
                    self.extended_engine.reset(stable_id)
                if self.classifier is not None and self.crop_fn is not None:
                    crop = self.crop_fn(frame, tp.bbox)
                    if crop is not None:
                        prediction = self.classifier.classify_crop(crop, device=device)
                        if prediction is not None:
                            cba_label, cba_conf = prediction.label.value, prediction.confidence
            evidence = self.engine.process(
                track_id=stable_id, keypoints_xy=tp.keypoints_xy,
                keypoints_confidence=kp_conf, frame_index=frame_index,
                timestamp=video_timestamp, detection_confidence=tp.confidence,
                cba_behavior=cba_label, cba_confidence=cba_conf,
            )
            if fresh_pose and self.live_eye_estimator is not None:
                evidence.eyes_closed_seconds = self.live_eye_estimator.update(
                    stable_id, frame, tp.keypoints_xy, kp_conf, video_timestamp)
            self._cached_evidence[stable_id] = evidence
            # Predicted/interpolated poses may advance temporal behavior
            # windows, but cannot create a new persisted identity by themselves.
            if fresh_pose:
                self._confirm_identity(stable_id, video_timestamp)
            evidences.append(evidence)
            track_objects_raw = associations.get(stable_id, [])
            live_pose = None
            if self.live_instant is not None and fresh_pose:
                # Live camera: judge this frame's pose now, and drop phone boxes that are really a raised hand.
                live_pose = self.live_instant.observe(stable_id, evidence, tp.keypoints_xy, kp_conf, tp.bbox, video_timestamp)
                track_objects_raw = self.live_instant.filter_objects(track_objects_raw, live_pose, tp.keypoints_xy, kp_conf, tp.bbox)
            track_objects = [o.object_class for o in track_objects_raw]
            if fresh_pose:
                secondary = self.extended_engine.process_track(
                    stable_id, evidence, tp.keypoints_xy, kp_conf,
                    track_objects_raw, objects_fresh=run_od,
                )
                if live_pose is not None:
                    instant = self.live_instant.classify(stable_id, live_pose, track_objects_raw, secondary, evidence, video_timestamp)
                    self.live_instant.apply_to_secondary(secondary, instant)
                    self.last_live_instant[stable_id] = instant
                    self.last_live_debug[stable_id] = {
                        "eyes_s": None if getattr(evidence, "eyes_closed_seconds", None) is None else round(float(evidence.eyes_closed_seconds), 2),
                        "head_drop": None if live_pose.head_drop is None else round(float(live_pose.head_drop), 2),
                        "roll": None if live_pose.head_roll is None else round(float(live_pose.head_roll)),
                        "objs": [f"{o.object_class} {o.confidence:.2f}" for o in track_objects_raw][:4],
                    }
                self._cached_secondary[stable_id] = deepcopy(secondary)
            else:
                secondary = deepcopy(self._cached_secondary[stable_id])
            # Presence comes from current OD association, independently of pose.
            secondary.mobile_phone_detected = "mobile_phone" in track_objects
            secondary.laptop_present = "laptop" in track_objects
            secondary.earphones_present = "earphones" in track_objects
            if not secondary.mobile_phone_detected:
                secondary.using_mobile_phone = False
            if not secondary.laptop_present:
                secondary.using_laptop = False
            self.last_frame_secondary[stable_id] = secondary
            interaction_context[stable_id] = {"bbox": tp.bbox, "yaw_deg": evidence.raw_yaw_deg}
            prepared.append((tp, stable_id, evidence, track_objects, secondary))

        # Resolve pairwise signals BEFORE any consumer copies this frame's state.
        if run_pose:
            self.extended_engine.evaluate_interactions(interaction_context, self.last_frame_secondary)
            for tid, secondary in self.last_frame_secondary.items():
                self._cached_secondary[tid] = deepcopy(secondary)

        for tp, stable_id, evidence, track_objects, secondary in prepared:
            canonical_label = format_canonical_behavior(evidence.stable_label, secondary)
            if self.live_instant is not None:
                # Live camera: the label shown is this frame's own label. Risk and alerts below still use the
                # confirmed (temporal) evidence, so a one-frame guess can never raise an alert.
                instant = self.last_live_instant.get(stable_id)
                if instant is not None:
                    canonical_label = instant.label
            risk = self.risk_tracker.ingest(
                stable_id, video_timestamp, evidence.stable_label, mode=self.mode,
                objects=track_objects, using_mobile_phone=secondary.using_mobile_phone,
                turning_around=secondary.turning_around,
                mobile_phone_detected=secondary.mobile_phone_detected,
                earphones_present=secondary.earphones_present, sleeping=secondary.sleeping,
            )
            self.last_frame_risk[stable_id] = risk
            confirmed = stable_id in self._confirmed_stable_ids
            if confirmed:
                track_row = self._ensure_track_row(stable_id, video_timestamp)
                # Alert signature follows the policy trigger, not display priority.
                reasons_text = " ".join(risk.reasons)
                if secondary.mobile_phone_detected:
                    trigger, trigger_objects = "Mobile Phone", ["mobile_phone"]
                elif "Sleeping" in reasons_text:
                    trigger, trigger_objects = "Sleeping", []
                elif "Earphones" in reasons_text:
                    trigger, trigger_objects = "Earphones", ["earphones"]
                else:
                    trigger, trigger_objects = "Turning Around", []
                self.event_engine.ingest(risk, video_timestamp, trigger, trigger_objects)
                self._record_behavior_observation(track_row, stable_id, canonical_label,
                                                  video_timestamp, risk_level=risk.level)
                self._snapshot_buffer.append(StateSnapshot(
                    session_id=self.session_id, track_id=stable_id, video_ts=video_timestamp,
                    behavior=canonical_label, confidence=tp.confidence,
                    risk_level=risk.level.value, risk_score=risk.score,
                    secondary_json=json.dumps(secondary.as_dict()),
                ))
                canonical_tracks.append(CanonicalTrackState(
                    session_id=self.session_id, frame_index=frame_index,
                    video_time=video_timestamp, student_id=f"Student-{stable_id}",
                    track_id=stable_id, bounding_box=tp.bbox,
                    tracking_confidence=float(tp.confidence), detection_confidence=float(tp.confidence),
                    active_behaviors=canonical_label,
                    stale_detection_flags={"pose_stale": pose_stale, "od_stale": od_stale},
                    risk_score=float(risk.score), risk_level=risk.level.value,
                    behavior_engine_version="v2.1-pose-policy", policy_mode=self.mode.value,
                    secondary_behaviors=secondary.as_dict(), detected_objects=track_objects,
                    keypoints_xy=tp.keypoints_xy, yaw_deg=evidence.raw_yaw_deg,
                ))

        # Capture a triggering frame immediately, including events open at EOF.
        for event in self.event_engine.active_events():
            self._persist_event(event, frame=frame)
        while self.event_engine.closed_events:
            self._persist_event(self.event_engine.closed_events.pop(0))
        metrics["behavior_processing_ms"] = (time.perf_counter() - t0) * 1000.0

        # Batch database snapshot flushing
        if len(self._snapshot_buffer) >= self.db_batch_size:
            t0 = time.perf_counter()
            self._flush_snapshot_buffer()
            metrics["database_persistence_ms"] = (time.perf_counter() - t0) * 1000.0
        else:
            metrics["database_persistence_ms"] = 0.0

        metrics["total_frame_ms"] = (time.perf_counter() - t_frame_start) * 1000.0

        # -------------------------------------------------------------------
        # 5. CANONICAL FRAME STATE CREATION & CALLBACKS
        # -------------------------------------------------------------------
        canonical_frame = CanonicalFrameState(
            session_id=self.session_id,
            frame_index=frame_index,
            video_time=video_timestamp,
            tracks=canonical_tracks,
            profiling_metrics=metrics,
        )
        self.last_canonical_frame = canonical_frame

        if self.on_canonical_frame is not None:
            try:
                self.on_canonical_frame(canonical_frame)
            except Exception as exc:
                logger.warning("on_canonical_frame callback failed at frame %s: %s", frame_index, exc)

        if self.on_frame_processed is not None:
            try:
                self.on_frame_processed(frame_index, video_timestamp, evidences)
            except Exception as exc:
                logger.warning("on_frame_processed callback failed at frame %s: %s", frame_index, exc)

        return evidences

    def _predict_tracked_people(self, timestamp):
        """Translate the latest tracked state between detector updates."""
        if not self._last_tracked_people:
            return []
        previous = {p.track_id: p for p in self._previous_tracked_people}
        predicted = []
        for person in self._last_tracked_people:
            old = previous.get(person.track_id)
            dx = dy = 0.0
            if old is not None:
                dx = ((person.bbox.x1 + person.bbox.x2) - (old.bbox.x1 + old.bbox.x2)) / 2.0
                dy = ((person.bbox.y1 + person.bbox.y2) - (old.bbox.y1 + old.bbox.y2)) / 2.0
            box = person.bbox
            moved_box = BoundingBox(
                x1=box.x1 + dx,
                y1=box.y1 + dy,
                x2=box.x2 + dx,
                y2=box.y2 + dy,
            )
            points = [(x + dx, y + dy) for x, y in person.keypoints_xy] if person.keypoints_xy else None
            predicted.append(replace(person, bbox=moved_box, keypoints_xy=points))
        return predicted

    def finalize(self, final_timestamp: float) -> None:
        for track_id in list(self._known_tracks):
            self.event_engine.force_close(track_id)
        while self.event_engine.closed_events:
            self._persist_event(self.event_engine.closed_events.pop(0), frame=None)

        # Flush any remaining snapshots in buffer
        self._flush_snapshot_buffer()
        self.db.commit()

