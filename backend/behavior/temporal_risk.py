"""Explicit mode policy; CBA is supplementary and never changes risk.
Scores express policy, not probabilities. Persistence is handled by detectors.
"""
from backend.behavior.schema import PoseBehaviorLabel
from backend.inference.schemas import SessionMode
from backend.risk.scorer import RiskLevel, RiskResult


# Classroom mode only: these need to last this long before they become an alert, so a blink, a nod or a
# passing earphone box never raises one. (Laptop use is deliberately not an alert.)
CLASSROOM_SLEEPING_ALERT_SECONDS = 5.0
CLASSROOM_EARPHONES_ALERT_SECONDS = 3.0
CLASSROOM_SUSTAIN_GRACE_SECONDS = 1.0   # a gap this short does not restart the count


class PoseTemporalRiskTracker:
    def __init__(self, window_seconds=30.0, min_persistence_seconds=6.0,
                 min_occurrences=3, threshold_medium=0.35, threshold_high=0.60,
                 threshold_critical=0.85, deviation_labels=None,
                 exam_mode_immediate_escalation_labels=None):
        # Retain constructor compatibility; historical scores cannot override policy.
        if not 0 <= threshold_medium < threshold_high < threshold_critical <= 1:
            raise ValueError("Risk thresholds must satisfy 0 <= medium < high < critical <= 1")
        self.high_score = (threshold_high + threshold_critical) / 2
        self._sustain = {}   # (track_id, kind) -> [first_active_ts, last_active_ts]

    def _sustained(self, track_id, kind, active, timestamp, needed_seconds):
        """True once `active` has held for `needed_seconds` (short gaps tolerated)."""
        key = (track_id, kind)
        state = self._sustain.get(key)
        if not active:
            if state is not None and timestamp - state[1] > CLASSROOM_SUSTAIN_GRACE_SECONDS:
                del self._sustain[key]
            return False
        if state is None or timestamp - state[1] > CLASSROOM_SUSTAIN_GRACE_SECONDS:
            state = self._sustain[key] = [timestamp, timestamp]
        state[1] = timestamp
        return timestamp - state[0] >= needed_seconds

    def ingest(self, track_id, timestamp, stable_label,
               mode=SessionMode.CLASSROOM_MODE, cba_behavior=None, objects=None,
               using_mobile_phone=False, using_laptop=False,
               earphones_present=False, turning_around=False,
               mobile_phone_detected=False, possible_mobile_phone_use=False, sleeping=False):
        mode = SessionMode(mode)
        reasons = []
        # A speculative use flag alone cannot establish a phone detection.
        phone = mobile_phone_detected or using_mobile_phone or "mobile_phone" in (objects or [])
        if phone:
            reasons.append("Mobile phone (mobile_phone) " +
                           ("usage confirmed" if using_mobile_phone else "detected and associated with student"))
        if mode == SessionMode.EXAM_MODE and turning_around:
            reasons.append("Confirmed Turning Around during examination")
        if mode == SessionMode.CLASSROOM_MODE:
            if self._sustained(track_id, "sleeping", bool(sleeping), timestamp, CLASSROOM_SLEEPING_ALERT_SECONDS):
                reasons.append("Sleeping during class (sustained)")
            if self._sustained(track_id, "earphones", bool(earphones_present), timestamp, CLASSROOM_EARPHONES_ALERT_SECONDS):
                reasons.append("Earphones in use during class (sustained)")
        if reasons:
            return RiskResult(track_id, RiskLevel.HIGH, self.high_score, reasons, mode)
        if stable_label == PoseBehaviorLabel.INSUFFICIENT_EVIDENCE:
            return RiskResult(track_id, RiskLevel.UNCERTAIN, 0.0,
                              ["Insufficient current pose evidence"], mode)
        return RiskResult(track_id, RiskLevel.LOW, 0.0,
                          ["No alert trigger under the current session policy"], mode)
