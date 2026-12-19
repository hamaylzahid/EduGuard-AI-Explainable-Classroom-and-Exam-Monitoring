"""
Generates and persists a real CSV report for a completed session.

CRITICAL identity rule (per product spec): every row is keyed off a
canonical Track row — the SAME stable, confirmed identity used by the
Student Table, Alerts, Evidence, and Timelines (see
backend/services/pose_primary_orchestrator.py's identity-confirmation
gate). This module never reads raw ByteTrack ids and never fabricates a
row for an identity that wasn't actually confirmed as a real student.
"""
from __future__ import annotations

import csv
import logging
from pathlib import Path
from typing import Optional

from backend.config.settings import settings
from backend.database.models import MonitoringSession, RiskEvent, Track

logger = logging.getLogger("eduguard.services.report_export")


def generate_session_csv_report(db, session_id: str) -> Optional[str]:
    """Writes one CSV row per canonical stable student (Track row) for this
    session, with session-level context repeated on every row and that
    student's real persisted events summarized inline — including, per
    event, whether it's still AI-only or has a human review decision (the
    report must not present "AI flagged" and "human confirmed" as the same
    thing). Excludes any Track an examiner confirmed as TEACHER/INVIGILATOR
    (Track.counts_as_student) — their rows are never written here, though
    their data is still preserved in the database for audit. Returns the
    saved file path, or None (never raises — report generation must not
    block session completion) if nothing could be written."""
    try:
        session = db.query(MonitoringSession).filter(MonitoringSession.id == session_id).first()
        if session is None:
            return None
        all_tracks = db.query(Track).filter(Track.session_id == session_id).order_by(Track.track_label).all()
        tracks = [t for t in all_tracks if t.counts_as_student]
        student_ids = {t.track_label.replace("Student-", "", 1) for t in tracks}
        events = [
            e for e in db.query(RiskEvent).filter(RiskEvent.session_id == session_id).all()
            if e.stable_track_id in student_ids
        ]
        events_by_track_id = {}
        for e in events:
            # e.stable_track_id is the same external stable id Track.track_label
            # is built from ("Student-<id>") — see the FK-mismatch caveat
            # documented in IMPLEMENTATION_STATUS.md session 6: this join
            # is deliberately done by that string, not the ORM relationship.
            events_by_track_id.setdefault(e.stable_track_id, []).append(e)

        out_dir = Path(settings.output_video_dir).parent / "reports"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{session_id}.csv"

        duration_seconds = max((t.last_seen_video_ts for t in tracks), default=0.0)
        video_name = Path(session.source_reference).name if session.source_reference else ""

        ai_flagged = human_confirmed = human_dismissed = human_further_review = 0
        for e in events:
            review = e.review
            if review is None:
                ai_flagged += 1
            elif review.decision == "CONFIRMED_CHEATING":
                human_confirmed += 1
            elif review.decision == "DISMISSED_FALSE_ALARM":
                human_dismissed += 1
            elif review.decision == "SUSPICIOUS_FURTHER_REVIEW":
                human_further_review += 1

        # Nobody "cheats" in a classroom: classroom sessions say "violation", exam sessions keep "cheating".
        is_classroom = session.mode == "CLASSROOM_MODE"
        confirmed_row_name = "human_confirmed_violations" if is_classroom else "human_confirmed_cheating"
        def decision_name(decision):
            return "CONFIRMED_VIOLATION" if (is_classroom and decision == "CONFIRMED_CHEATING") else decision

        with open(out_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            # Summary block first — the whole point of separating this from
            # the per-student rows is so "8 flagged" is never read as "8
            # confirmed cheating cases" (the AI is assistive, not a verdict).
            writer.writerow(["EDUGUARD AI SESSION REPORT"])
            writer.writerow(["session_id", session_id])
            writer.writerow(["session_name", session.session_name or ""])
            writer.writerow(["date_time", session.started_at.isoformat() if session.started_at else ""])
            writer.writerow(["video_name", video_name])
            writer.writerow(["video_duration_seconds", f"{duration_seconds:.1f}"])
            writer.writerow(["mode", session.mode])
            writer.writerow(["ai_flagged_events_unreviewed", ai_flagged])
            writer.writerow([confirmed_row_name, human_confirmed])
            writer.writerow(["human_dismissed_false_alarm", human_dismissed])
            writer.writerow(["human_flagged_further_review", human_further_review])
            writer.writerow([])
            writer.writerow([
                "stable_student_id", "student_first_seen_s", "student_last_seen_s", "student_observed_duration_s",
                "dominant_behavior", "latest_risk_level", "alert_count", "event_summary",
            ])
            for t in tracks:
                external_id = t.track_label.replace("Student-", "", 1)
                student_events = events_by_track_id.get(external_id, [])
                event_summary = "; ".join(
                    f"{e.start_video_ts:.1f}s:{e.risk_level}:{decision_name(e.review.decision) if e.review else 'AI_FLAGGED_UNREVIEWED'}"
                    for e in sorted(student_events, key=lambda e: e.start_video_ts)
                )
                writer.writerow([
                    external_id,
                    f"{t.first_seen_video_ts:.1f}",
                    f"{t.last_seen_video_ts:.1f}",
                    f"{max(0.0, t.last_seen_video_ts - t.first_seen_video_ts):.1f}",
                    t.dominant_behavior or "",
                    t.latest_risk_level or "UNCERTAIN",
                    len(student_events),
                    event_summary,
                ])
        return str(out_path)
    except Exception as exc:  # noqa: BLE001 — report generation must never break session completion
        logger.warning("CSV report generation failed for session %s: %s", session_id, exc)
        return None
