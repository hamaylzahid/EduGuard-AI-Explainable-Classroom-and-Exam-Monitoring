"""
Reusable per-track coverage diagnostics (architecture-direction §12).
Refactored out of scripts/diagnose_tracking.py into an importable,
unit-testable module — the script becomes a thin CLI wrapper around this.
"""
from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

Point = Tuple[float, float]


@dataclass
class TrackCoverageReport:
    track_id: str
    first_frame: int
    last_frame: int
    frames_observed: int
    coverage_pct_of_video: float
    span_pct_of_video: float
    gap_count: int
    gaps: List[Tuple[int, int]] = field(default_factory=list)  # (frame_after_gap_start, gap_length)


class TrackCoverageDiagnostics:
    """Ingest (track_id, frame_index, centroid) observations, then compute
    a coverage report per track plus a candidate-ID-switch heuristic. This
    is an explicit heuristic with no ground truth backing it — see
    compute_candidate_switches()."""

    def __init__(self):
        self._frames: Dict[str, List[int]] = defaultdict(list)
        self._centroids: Dict[str, Dict[int, Point]] = defaultdict(dict)

    def ingest(self, track_id: str, frame_index: int, centroid: Optional[Point] = None) -> None:
        self._frames[track_id].append(frame_index)
        if centroid is not None:
            self._centroids[track_id][frame_index] = centroid

    def track_ids(self) -> List[str]:
        return list(self._frames.keys())

    def coverage_report(self, total_frames_read: int) -> Dict[str, TrackCoverageReport]:
        reports: Dict[str, TrackCoverageReport] = {}
        for tid, frames in self._frames.items():
            frames_sorted = sorted(frames)
            first_f, last_f = frames_sorted[0], frames_sorted[-1]
            coverage_pct = (len(frames_sorted) / total_frames_read * 100) if total_frames_read else 0.0
            span_pct = ((last_f - first_f + 1) / total_frames_read * 100) if total_frames_read else 0.0

            gaps: List[Tuple[int, int]] = []
            for prev, cur in zip(frames_sorted, frames_sorted[1:]):
                if cur - prev > 1:
                    gaps.append((cur, cur - prev - 1))  # (frame where track resumes, missing frame count)

            reports[tid] = TrackCoverageReport(
                track_id=tid, first_frame=first_f, last_frame=last_f,
                frames_observed=len(frames_sorted),
                coverage_pct_of_video=round(coverage_pct, 2),
                span_pct_of_video=round(span_pct, 2),
                gap_count=len(gaps), gaps=gaps,
            )
        return reports

    def compute_candidate_switches(
        self, max_gap_frames: int = 15, max_centroid_distance_px: float = 150.0,
    ) -> List[Dict]:
        """HEURISTIC ONLY — flags (ending_track, starting_track) pairs where
        one track's last-seen position is spatially close to another
        track's first-seen position within a short frame gap. This is a
        lead for manual review, not a measured ID-switch count; no ground
        truth exists to validate it against."""
        candidates = []
        last_seen: Dict[str, Tuple[int, Point]] = {}
        first_seen: Dict[str, Tuple[int, Point]] = {}
        for tid, frame_centroids in self._centroids.items():
            if not frame_centroids:
                continue
            frames_sorted = sorted(frame_centroids.keys())
            first_seen[tid] = (frames_sorted[0], frame_centroids[frames_sorted[0]])
            last_seen[tid] = (frames_sorted[-1], frame_centroids[frames_sorted[-1]])

        for a, (a_last_frame, a_last_c) in last_seen.items():
            for b, (b_first_frame, b_first_c) in first_seen.items():
                if a == b:
                    continue
                gap = b_first_frame - a_last_frame
                if 0 < gap <= max_gap_frames:
                    dist = math.hypot(a_last_c[0] - b_first_c[0], a_last_c[1] - b_first_c[1])
                    if dist <= max_centroid_distance_px:
                        candidates.append({
                            "ending_track": a, "starting_track": b,
                            "frame_gap": gap, "centroid_distance_px": round(dist, 1),
                        })
        return candidates
