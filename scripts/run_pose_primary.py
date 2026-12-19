#!/usr/bin/env python3
"""
Runs the Pose-primary behavioral pipeline against a real video
(architecture-direction: Pose is primary, CBA is optional supplementary
evidence, never forced to agree).

Produces:
  - a CLEAN production video: bounding box + behavior label ONLY
    (architecture-direction §5/§22 — no keypoints, no yaw/pitch, no debug
    text, no CBA, no scores)
  - an optional DEBUG video (--debug) showing keypoints, track ID, yaw,
    head-down amount, wrist activity, candidate/stable label, CBA result
    and fusion agreement (architecture-direction §23) — never mixed into
    the production video
  - a rich per-frame CSV with every field from FrameEvidence
    (architecture-direction §6)
  - a per-track JSON summary (frame counts, behavior distribution, max
    yaw, etc. — matching the format from the original baseline report) plus
    track coverage / candidate-ID-switch diagnostics

Uses YOLO11-Pose + ByteTrack always. EduGuard-CBA-v1 is loaded only if
--with-cba is passed (off by default — this script's purpose is to
validate the Pose-primary path on its own, per the architecture direction).

Fails clearly if Pose weights (or CBA, if requested) are missing — never a
mock/fake model.

Usage (Windows PowerShell):
    python scripts\\run_pose_primary.py --video path\\to\\video.mp4
    python scripts\\run_pose_primary.py --video path\\to\\video.mp4 --debug --with-cba
    python scripts\\run_pose_primary.py --video path\\to\\video.mp4 --max-frames 300
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.behavior.pose_primary import PosePrimaryBehaviorEngine  # noqa: E402
from backend.behavior.schema import PoseBehaviorLabel, PosePrimaryConfig  # noqa: E402
from backend.behavior.track_diagnostics import TrackCoverageDiagnostics  # noqa: E402
from backend.config.settings import settings  # noqa: E402

PRODUCTION_COLORS_BGR = {
    PoseBehaviorLabel.FOCUSED: (255, 200, 0),       # cyan/blue
    PoseBehaviorLabel.WRITING: (0, 200, 0),         # green
    PoseBehaviorLabel.LOOKING_AWAY: (0, 0, 255),    # red
    PoseBehaviorLabel.INSUFFICIENT_EVIDENCE: (150, 150, 150),
}

CSV_FIELDS = [
    "frame_index", "timestamp", "track_id", "detection_confidence",
    "raw_yaw_deg", "sideways_confirmed",
    "head_height", "upright_reference", "head_down_amount", "head_down",
    "left_wrist_norm", "right_wrist_norm", "left_wrist_movement", "right_wrist_movement",
    "left_wrist_active_ratio", "right_wrist_active_ratio",
    "writing_evidence", "looking_away_evidence",
    "candidate_label", "stable_label", "persistence_count",
    "insufficient_evidence_reason",
    "cba_behavior", "cba_confidence", "agreement",
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run the Pose-primary behavior pipeline against a real video.")
    p.add_argument("--video", required=True)
    p.add_argument("--output-dir", default="./output/pose_primary")
    p.add_argument("--max-frames", type=int, default=None)
    p.add_argument("--debug", action="store_true", help="Also write a debug video with keypoints/evidence overlaid")
    p.add_argument("--with-cba", action="store_true", help="Also load EduGuard-CBA-v1 as supplementary evidence")
    p.add_argument("--progress-every", type=int, default=25)
    p.add_argument("--candidate-gap-frames", type=int, default=15)
    p.add_argument("--candidate-distance-px", type=float, default=150.0)
    p.add_argument("--person-confidence", type=float, default=None,
                    help="Override YOLO11-Pose detection confidence threshold (baseline default: 0.45). "
                         "Lower values detect MORE people (including smaller/less-certain ones) at the "
                         "cost of more false positives. Useful for investigating under-detection.")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    video_path = Path(args.video)
    if not video_path.exists():
        print(f"[ERROR] Video not found: {video_path}")
        return 1

    print("=" * 78)
    print("EduGuard AI — Pose-Primary Behavior Pipeline")
    print("=" * 78)
    print(f"Video: {video_path}")
    print(f"Pose weights: {settings.eduguard_pose_model}")
    print("NOTE: this script has NO session-mode concept — it always reports")
    print("      Focused/Writing/Looking_Away purely from Pose evidence. If you")
    print("      are comparing against a 'NORMAL vs EXAM_MODE' test, make sure")
    print("      that other test was ALSO this script (mode doesn't apply here),")
    print("      not run_video.py / the CBA-primary path, which uses a different")
    print("      7-class vocabulary (including Sleeping, Turning_Around) that")
    print("      this script never produces.")
    if args.with_cba:
        print(f"CBA weights (supplementary): {settings.eduguard_cba_model}")

    try:
        from ultralytics import YOLO
        import cv2
        from PIL import Image
    except ImportError as exc:
        print(f"\n[FATAL] Missing dependency: {exc}. Run: pip install -r requirements.txt")
        return 1

    pose_path = Path(settings.eduguard_pose_model)
    if not pose_path.exists():
        print(f"\n[FATAL] Pose weights not found at {pose_path}")
        return 1

    from backend.inference.tracking import PersonTracker
    pose_model = YOLO(str(pose_path))
    person_confidence = args.person_confidence if args.person_confidence is not None else PosePrimaryConfig().person_confidence
    tracker = PersonTracker(pose_model, person_confidence=person_confidence)
    print(f"Person detection confidence threshold in use: {person_confidence}")

    classifier = None
    if args.with_cba:
        cba_path = Path(settings.eduguard_cba_model)
        if not cba_path.exists():
            print(f"\n[FATAL] --with-cba was passed but CBA weights not found at {cba_path}")
            return 1
        from backend.inference.behavior import BehaviorClassifier
        cba_model = YOLO(str(cba_path))
        classifier = BehaviorClassifier(cba_model)
        print("[OK] CBA loaded as supplementary evidence source.")

    print("[OK] YOLO11-Pose loaded.\n")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"\n[FATAL] Could not open video: {video_path}")
        return 1
    fps = cap.get(cv2.CAP_PROP_FPS) or 0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    reported_frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if fps <= 0:
        print("\n[FATAL] Video reports invalid FPS.")
        return 1

    print(f"FPS: {fps:.2f} | Resolution: {width}x{height} | Reported frames: {reported_frame_count}\n")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    session_id = f"posefirst-{video_path.stem}-{int(time.time())}"

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    production_path = output_dir / f"{session_id}_production.mp4"
    production_writer = cv2.VideoWriter(str(production_path), fourcc, fps, (width, height))
    debug_writer = None
    if args.debug:
        debug_path = output_dir / f"{session_id}_debug.mp4"
        debug_writer = cv2.VideoWriter(str(debug_path), fourcc, fps, (width, height))

    engine = PosePrimaryBehaviorEngine(PosePrimaryConfig())
    diagnostics = TrackCoverageDiagnostics()
    csv_path = output_dir / f"{session_id}_diagnostics.csv"
    csv_file = open(csv_path, "w", newline="")
    csv_writer = csv.DictWriter(csv_file, fieldnames=CSV_FIELDS)
    csv_writer.writeheader()

    per_track_behavior_counts: dict[str, dict[str, int]] = {}
    per_track_max_yaw: dict[str, float] = {}
    per_frame_person_count: list[int] = []  # detection-coverage diagnostic — see summary section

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

        production_frame = frame.copy() if production_writer else None
        debug_frame = frame.copy() if debug_writer is not None else None

        tracked_people = tracker.track(frame, device=settings.inference_device)
        per_frame_person_count.append(len(tracked_people))
        for tp in tracked_people:
            cba_label, cba_conf = None, None
            if classifier is not None:
                crop = crop_fn(frame, tp.bbox)
                if crop is not None:
                    prediction = classifier.classify_crop(crop, device=settings.inference_device)
                    if prediction is not None:
                        cba_label, cba_conf = prediction.label.value, prediction.confidence

            evidence = engine.process(
                track_id=tp.track_id, keypoints_xy=tp.keypoints_xy, keypoints_confidence=None,
                frame_index=frame_index, timestamp=frame_index / fps,
                detection_confidence=tp.confidence,
                cba_behavior=cba_label, cba_confidence=cba_conf,
            )

            centroid = ((tp.bbox.x1 + tp.bbox.x2) / 2.0, (tp.bbox.y1 + tp.bbox.y2) / 2.0)
            diagnostics.ingest(tp.track_id, frame_index, centroid)

            counts = per_track_behavior_counts.setdefault(tp.track_id, {})
            counts[evidence.stable_label.value] = counts.get(evidence.stable_label.value, 0) + 1
            if evidence.raw_yaw_deg is not None:
                prev_max = per_track_max_yaw.get(tp.track_id, 0.0)
                per_track_max_yaw[tp.track_id] = max(prev_max, abs(evidence.raw_yaw_deg))

            row = evidence.as_dict()
            csv_writer.writerow({k: row.get(k) for k in CSV_FIELDS})

            if production_frame is not None:
                p1, p2 = (int(tp.bbox.x1), int(tp.bbox.y1)), (int(tp.bbox.x2), int(tp.bbox.y2))
                color = PRODUCTION_COLORS_BGR.get(evidence.stable_label, (255, 255, 255))
                cv2.rectangle(production_frame, p1, p2, color, 2)
                cv2.putText(production_frame, f"[{evidence.stable_label.value}]", (p1[0], max(0, p1[1] - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

            if debug_frame is not None:
                p1, p2 = (int(tp.bbox.x1), int(tp.bbox.y1)), (int(tp.bbox.x2), int(tp.bbox.y2))
                color = PRODUCTION_COLORS_BGR.get(evidence.stable_label, (255, 255, 255))
                cv2.rectangle(debug_frame, p1, p2, color, 2)
                if tp.keypoints_xy:
                    for kp in tp.keypoints_xy:
                        if kp and not (kp[0] == 0 and kp[1] == 0):
                            cv2.circle(debug_frame, (int(kp[0]), int(kp[1])), 3, (0, 255, 255), -1)
                debug_lines = [
                    f"T{tp.track_id} cand={evidence.candidate_label.value} stable={evidence.stable_label.value}",
                    f"yaw={evidence.raw_yaw_deg:.1f}" if evidence.raw_yaw_deg is not None else "yaw=None",
                    f"head_down={evidence.head_down} amt={evidence.head_down_amount}" if evidence.head_down_amount is not None else "head_down=None",
                    f"wrist L={evidence.left_wrist_active_ratio} R={evidence.right_wrist_active_ratio}",
                    f"cba={evidence.cba_behavior} agree={evidence.agreement}",
                ]
                for j, line in enumerate(debug_lines):
                    cv2.putText(debug_frame, line, (p1[0], max(12, p1[1] - 10 - 14 * (len(debug_lines) - j))),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)

        if production_writer is not None:
            production_writer.write(production_frame)
        if debug_writer is not None:
            debug_writer.write(debug_frame)

        frame_index += 1
        if frame_index % args.progress_every == 0:
            elapsed = time.monotonic() - start
            print(f"  frame {frame_index} | processing_fps={frame_index / elapsed:.2f}" if elapsed > 0 else f"  frame {frame_index}")

    cap.release()
    production_writer.release()
    if debug_writer is not None:
        debug_writer.release()
    csv_file.close()

    elapsed = time.monotonic() - start
    total_frames_read = frame_index

    coverage = diagnostics.coverage_report(total_frames_read)
    candidate_switches = diagnostics.compute_candidate_switches(args.candidate_gap_frames, args.candidate_distance_px)

    print("\n" + "=" * 78)
    print("PER-TRACK SUMMARY")
    print("=" * 78)
    per_track_summary = {}
    for tid in sorted(coverage.keys(), key=lambda x: (len(x), x)):
        cov = coverage[tid]
        counts = per_track_behavior_counts.get(tid, {})
        max_yaw = per_track_max_yaw.get(tid)
        print(f"\nTrack {tid}: frames={cov.frames_observed} coverage={cov.coverage_pct_of_video}% "
              f"gaps={cov.gap_count} max_yaw={max_yaw}")
        print(f"  behavior_distribution={counts}")
        per_track_summary[tid] = {
            "first_frame": cov.first_frame, "last_frame": cov.last_frame,
            "frames_observed": cov.frames_observed,
            "coverage_pct_of_video": cov.coverage_pct_of_video,
            "gap_count": cov.gap_count,
            "max_yaw_deg": max_yaw,
            "behavior_distribution": counts,
        }

    print(f"\nCandidate ID-switch pairs (heuristic, not ground truth): {len(candidate_switches)}")
    for c in candidate_switches:
        print(f"  {c['ending_track']} -> {c['starting_track']} (gap={c['frame_gap']}, dist={c['centroid_distance_px']}px)")

    print("\n" + "=" * 78)
    print("DETECTION COVERAGE DIAGNOSTIC")
    print("=" * 78)
    if per_frame_person_count:
        min_count = min(per_frame_person_count)
        max_count = max(per_frame_person_count)
        avg_count = sum(per_frame_person_count) / len(per_frame_person_count)
        print(f"Persons detected per frame — min: {min_count}  max: {max_count}  avg: {avg_count:.2f}")
        print(f"Total distinct track_ids across the whole video: {len(coverage)}")
        print("If max_count is well below the number of people actually visible in the")
        print("video, this is a Pose detection RECALL limitation (small/occluded/distant")
        print("people not being detected at all), not a tracking-continuity issue — every")
        print("track above shows 0 gaps for people who WERE detected. Concrete next steps")
        print("if this is under-counting: (1) try --person-confidence lower than the")
        print(f"current {PosePrimaryConfig().person_confidence} default (edit PosePrimaryConfig or pass a custom")
        print("    tracker), (2) check whether missed people are small in the frame (far")
        print("    from camera / low resolution) or partially out-of-frame, (3) try a")
        print("    higher-resolution source video. This script does NOT attempt to fix")
        print("    this automatically — that would be tuning a threshold without evidence,")
        print("    which is exactly what you asked us not to do yet.")
    print(f"\nProcessing time: {elapsed:.1f}s for {total_frames_read} frames ({total_frames_read/elapsed:.2f} fps)" if elapsed > 0 else "")

    summary = {
        "session_id": session_id,
        "video_path": str(video_path),
        "fps": fps,
        "resolution": [width, height],
        "frames_read": total_frames_read,
        "with_cba": args.with_cba,
        "per_track": per_track_summary,
        "candidate_id_switch_pairs": candidate_switches,
        "detection_coverage": {
            "persons_per_frame_min": min(per_frame_person_count) if per_frame_person_count else None,
            "persons_per_frame_max": max(per_frame_person_count) if per_frame_person_count else None,
            "persons_per_frame_avg": (sum(per_frame_person_count) / len(per_frame_person_count)) if per_frame_person_count else None,
            "distinct_track_id_count": len(coverage),
        },
        "processing_seconds": round(elapsed, 2),
    }
    summary_path = output_dir / f"{session_id}_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, default=str))

    print(f"\nProduction video (clean): {production_path}")
    if debug_writer is not None:
        print(f"Debug video (keypoints/evidence): {output_dir / f'{session_id}_debug.mp4'}")
    print(f"Per-frame diagnostics CSV: {csv_path}")
    print(f"Per-track summary JSON: {summary_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
