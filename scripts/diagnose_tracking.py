#!/usr/bin/env python3
"""
Tracking diagnostic — measures, per track_id, exactly what the real video
run showed, instead of assuming ID churn caused the zero-events result.

For every track_id, reports:
  - first frame, last frame observed
  - number of frames observed, and what % of the video that is
  - number of behavior (CBA) classifications, and their distribution
  - Pose-derived evidence distribution (wrist-raised / head-down / yaw
    counts) via backend/inference/pose_behavior.py
  - candidate ID-switch pairs: track A ends near where track B starts, both
    spatially close (bbox centroid) and temporally close (within a small
    frame gap) — an explicit, labeled HEURISTIC, not a ground-truth measure
    of actual re-identification. No ground truth exists for this without
    manual labeling; this diagnostic says so rather than presenting the
    heuristic as fact.

Uses ONLY YOLO11-Pose (+ByteTrack) and EduGuard-CBA-v1 — no OD, since
tracking/behavior is the question here, not objects.

Usage (Windows PowerShell):
    python scripts\\diagnose_tracking.py --video path\\to\\video.mp4
    python scripts\\diagnose_tracking.py --video path\\to\\video.mp4 --max-frames 300 --candidate-gap-frames 15 --candidate-distance-px 150
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.config.settings import settings  # noqa: E402
from backend.inference.pose_behavior import PoseBehaviorTracker  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Diagnose per-track coverage and candidate ID switches on a real video.")
    p.add_argument("--video", required=True)
    p.add_argument("--output-dir", default="./output")
    p.add_argument("--max-frames", type=int, default=None)
    p.add_argument("--candidate-gap-frames", type=int, default=15,
                    help="Max frame gap between one track ending and another starting to flag as a candidate ID switch")
    p.add_argument("--candidate-distance-px", type=float, default=150.0,
                    help="Max centroid distance (px) between the ending and starting bbox to flag as a candidate ID switch")
    return p.parse_args()


def centroid(bbox) -> Tuple[float, float]:
    return (bbox.x1 + bbox.x2) / 2.0, (bbox.y1 + bbox.y2) / 2.0


def main() -> int:
    args = parse_args()
    video_path = Path(args.video)
    if not video_path.exists():
        print(f"[ERROR] Video not found: {video_path}")
        return 1

    print("=" * 78)
    print("EduGuard AI — Tracking Diagnostic")
    print("=" * 78)
    print(f"Video: {video_path}")
    print(f"Pose weights: {settings.eduguard_pose_model}")
    print(f"CBA weights : {settings.eduguard_cba_model}")

    try:
        from ultralytics import YOLO
        import cv2
        from PIL import Image
    except ImportError as exc:
        print(f"\n[FATAL] Missing dependency: {exc}. Run: pip install -r requirements.txt")
        return 1

    pose_path = Path(settings.eduguard_pose_model)
    cba_path = Path(settings.eduguard_cba_model)
    if not pose_path.exists():
        print(f"\n[FATAL] Pose weights not found at {pose_path}")
        return 1
    if not cba_path.exists():
        print(f"\n[FATAL] CBA weights not found at {cba_path}")
        return 1

    from backend.inference.behavior import BehaviorClassifier
    from backend.inference.tracking import PersonTracker

    pose_model = YOLO(str(pose_path))
    cba_model = YOLO(str(cba_path))
    tracker = PersonTracker(pose_model)
    classifier = BehaviorClassifier(cba_model)
    pose_behavior_tracker = PoseBehaviorTracker()

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"\n[FATAL] Could not open video: {video_path}")
        return 1
    fps = cap.get(cv2.CAP_PROP_FPS) or 0
    reported_frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if fps <= 0:
        print("\n[FATAL] Video reports invalid FPS.")
        return 1

    print(f"FPS: {fps:.2f} | Reported frame count: {reported_frame_count}\n")
    print("Processing (Pose+ByteTrack+CBA, no OD)...\n")

    # per-track accumulators
    frames_seen: Dict[str, List[int]] = defaultdict(list)
    behavior_counts: Dict[str, Counter] = defaultdict(Counter)
    pose_evidence_counts: Dict[str, Counter] = defaultdict(Counter)
    last_bbox_by_track: Dict[str, Tuple[int, Tuple[float, float]]] = {}  # track_id -> (last_frame, centroid)
    first_bbox_by_track: Dict[str, Tuple[int, Tuple[float, float]]] = {}  # track_id -> (first_frame, centroid)

    def crop_fn(frame, bbox):
        h, w = frame.shape[:2]
        x1, y1 = max(0, int(bbox.x1)), max(0, int(bbox.y1))
        x2, y2 = min(w, int(bbox.x2)), min(h, int(bbox.y2))
        if x2 <= x1 or y2 <= y1:
            return None
        crop_bgr = frame[y1:y2, x1:x2]
        return Image.fromarray(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB))

    frame_index = 0
    start = time.monotonic()
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if args.max_frames is not None and frame_index >= args.max_frames:
            break

        tracked_people = tracker.track(frame, device=settings.inference_device)
        for tp in tracked_people:
            tid = tp.track_id
            frames_seen[tid].append(frame_index)
            c = centroid(tp.bbox)
            if tid not in first_bbox_by_track:
                first_bbox_by_track[tid] = (frame_index, c)
            last_bbox_by_track[tid] = (frame_index, c)

            crop = crop_fn(frame, tp.bbox)
            if crop is not None:
                prediction = classifier.classify_crop(crop, device=settings.inference_device)
                if prediction is not None:
                    behavior_counts[tid][prediction.label.value] += 1

            evidence = pose_behavior_tracker.compute(
                track_id=tid, keypoints_xy=tp.keypoints_xy, keypoints_confidence=None,
                timestamp=frame_index / fps,
            )
            if evidence.wrist_above_shoulder is True:
                pose_evidence_counts[tid]["wrist_raised"] += 1
            if evidence.head_down_score is not None and evidence.head_down_score >= 12.0:
                pose_evidence_counts[tid]["head_down"] += 1
            if evidence.yaw_deg is not None and abs(evidence.yaw_deg) >= 20.0:
                pose_evidence_counts[tid]["large_yaw"] += 1
            if evidence.low_movement is True:
                pose_evidence_counts[tid]["low_movement"] += 1

        frame_index += 1
        if frame_index % 50 == 0:
            print(f"  frame {frame_index}... ({len(frames_seen)} distinct track_ids so far)")

    cap.release()
    elapsed = time.monotonic() - start
    total_frames_read = frame_index

    # --- candidate ID-switch detection (explicit heuristic, not ground truth) ---
    candidate_switches = []
    track_ids = list(frames_seen.keys())
    for a in track_ids:
        a_last_frame, a_last_c = last_bbox_by_track[a]
        for b in track_ids:
            if a == b:
                continue
            b_first_frame, b_first_c = first_bbox_by_track[b]
            gap = b_first_frame - a_last_frame
            if 0 < gap <= args.candidate_gap_frames:
                dist = math.hypot(a_last_c[0] - b_first_c[0], a_last_c[1] - b_first_c[1])
                if dist <= args.candidate_distance_px:
                    candidate_switches.append({
                        "ending_track": a, "starting_track": b,
                        "frame_gap": gap, "centroid_distance_px": round(dist, 1),
                    })

    # --- report ---
    print("\n" + "=" * 78)
    print("PER-TRACK REPORT")
    print("=" * 78)
    per_track_report = {}
    for tid in sorted(track_ids, key=lambda x: (len(x), x)):
        frames = frames_seen[tid]
        first_f, last_f = min(frames), max(frames)
        coverage_pct = (len(frames) / total_frames_read * 100) if total_frames_read else 0.0
        span_pct = ((last_f - first_f + 1) / total_frames_read * 100) if total_frames_read else 0.0
        n_classifications = sum(behavior_counts[tid].values())
        print(f"\nTrack {tid}:")
        print(f"  first_frame={first_f}  last_frame={last_f}  frames_observed={len(frames)}")
        print(f"  coverage_of_video={coverage_pct:.1f}%  (span from first->last = {span_pct:.1f}% of video)")
        print(f"  cba_classifications={n_classifications}  distribution={dict(behavior_counts[tid])}")
        print(f"  pose_evidence_counts={dict(pose_evidence_counts[tid])}")
        per_track_report[tid] = {
            "first_frame": first_f, "last_frame": last_f, "frames_observed": len(frames),
            "coverage_pct_of_video": round(coverage_pct, 2), "span_pct_of_video": round(span_pct, 2),
            "cba_classification_count": n_classifications,
            "cba_behavior_distribution": dict(behavior_counts[tid]),
            "pose_evidence_distribution": dict(pose_evidence_counts[tid]),
        }

    print("\n" + "=" * 78)
    print(f"CANDIDATE ID-SWITCH PAIRS (heuristic: ends within {args.candidate_gap_frames} frames AND "
          f"within {args.candidate_distance_px}px of where another track starts — NOT ground truth)")
    print("=" * 78)
    if candidate_switches:
        for c in candidate_switches:
            print(f"  track {c['ending_track']} -> track {c['starting_track']}  "
                  f"(gap={c['frame_gap']} frames, centroid_dist={c['centroid_distance_px']}px)")
    else:
        print("  None found under current thresholds.")
    print(f"\nTotal distinct track_ids: {len(track_ids)}")
    print(f"Total candidate ID-switch pairs: {len(candidate_switches)}")
    print("NOTE: this heuristic can both over- and under-count real switches — it has")
    print("      no ground truth to validate against. Treat it as a lead for manual")
    print("      video review, not a measured accuracy number.")
    print(f"\nProcessing time: {elapsed:.1f}s for {total_frames_read} frames")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results = {
        "video_path": str(video_path),
        "fps": fps,
        "total_frames_read": total_frames_read,
        "distinct_track_id_count": len(track_ids),
        "per_track": per_track_report,
        "candidate_id_switch_pairs": candidate_switches,
        "candidate_id_switch_heuristic_params": {
            "max_gap_frames": args.candidate_gap_frames,
            "max_centroid_distance_px": args.candidate_distance_px,
        },
        "processing_seconds": round(elapsed, 2),
    }
    out_path = output_dir / f"tracking_diagnostic_{video_path.stem}_{int(time.time())}.json"
    out_path.write_text(json.dumps(results, indent=2, default=str))
    print(f"\nFull report saved to: {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
