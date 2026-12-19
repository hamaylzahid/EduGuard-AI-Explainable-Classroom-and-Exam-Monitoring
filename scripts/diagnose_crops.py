#!/usr/bin/env python3
"""
Crop/CBA diagnostic — investigates the "Sleeping" bias by making it
inspectable, instead of concluding CBA is biased from aggregate numbers
alone. For a sample of frames, saves:

  - the actual person crop images CBA received (so you can SEE what CBA saw)
  - the full frame with the Pose bbox drawn on it (so you can check the
    crop coordinates are actually on the right person)
  - a JSON manifest with, per crop: track_id, frame_index, pose bbox,
    keypoint count, crop pixel dimensions (pre-resize), the imgsz passed to
    CBA, CBA top-1 + confidence, CBA's full class-name mapping for this
    model instance, basic crop pixel stats (mean/std brightness — flags a
    degenerate all-black/corrupt crop), and the fused (Pose+CBA) evidence.

This directly targets your 7 questions:
  1. Does CBA really predict Sleeping on these crops      -> cba_top1_class in the manifest, crops on disk to look at
  2. Are the crop coordinates correct                      -> annotated full frame + pose_bbox in manifest
  3. Is the correct person being cropped                   -> visually inspect the saved crop vs. the annotated frame
  4. Is crop preprocessing correct                         -> crop_width/crop_height/mean_brightness/std_brightness in manifest
  5. Are Pose/CBA temporally aligned                        -> both computed from the SAME frame object in this script, frame_index logged for both
  6. Is CBA receiving the expected 224x224 input            -> cba_imgsz_param logged; ultralytics resizes internally, logged explicitly
  7. Is the class mapping correct                           -> cba_class_names (this model instance's actual live mapping) in the manifest

Usage (Windows PowerShell):
    python scripts\\diagnose_crops.py --video path\\to\\video.mp4 --max-samples 20
    python scripts\\diagnose_crops.py --video path\\to\\video.mp4 --max-samples 20 --frame-stride 10
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.config.settings import settings  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Save real person crops + CBA predictions + Pose evidence for visual inspection.")
    p.add_argument("--video", required=True)
    p.add_argument("--output-dir", default="./output/crop_diagnostic")
    p.add_argument("--max-samples", type=int, default=20, help="Max number of person-crops to save")
    p.add_argument("--frame-stride", type=int, default=5, help="Only consider every Nth frame (keeps samples spread out)")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    video_path = Path(args.video)
    if not video_path.exists():
        print(f"[ERROR] Video not found: {video_path}")
        return 1

    print("=" * 78)
    print("EduGuard AI — Crop / CBA Diagnostic")
    print("=" * 78)
    print(f"Video: {video_path}")

    try:
        from ultralytics import YOLO
        import cv2
        import numpy as np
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
    from backend.inference.fusion import fuse_behavior
    from backend.inference.pose_behavior import PoseBehaviorTracker
    from backend.inference.tracking import PersonTracker

    pose_model = YOLO(str(pose_path))
    cba_model = YOLO(str(cba_path))
    tracker = PersonTracker(pose_model)
    classifier = BehaviorClassifier(cba_model)
    pose_behavior_tracker = PoseBehaviorTracker()

    cba_class_names = cba_model.names if isinstance(cba_model.names, dict) else dict(enumerate(cba_model.names))
    print(f"\nCBA live class mapping (item 7 — class mapping check): {cba_class_names}")
    print(f"CBA configured input size (item 6): {classifier.image_size}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"\n[FATAL] Could not open video: {video_path}")
        return 1
    fps = cap.get(cv2.CAP_PROP_FPS) or 0
    if fps <= 0:
        print("\n[FATAL] Video reports invalid FPS.")
        return 1

    output_dir = Path(args.output_dir)
    crops_dir = output_dir / "crops"
    frames_dir = output_dir / "annotated_frames"
    crops_dir.mkdir(parents=True, exist_ok=True)
    frames_dir.mkdir(parents=True, exist_ok=True)

    manifest = []
    saved = 0
    frame_index = 0

    print(f"\nSampling up to {args.max_samples} person-crops (every {args.frame_stride}th frame)...\n")

    while saved < args.max_samples:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_index % args.frame_stride != 0:
            frame_index += 1
            continue

        # item 5 (temporal alignment): tracked_people and every crop below
        # are computed from this SAME `frame` object, same frame_index —
        # there is no separate frame read between Pose and CBA.
        tracked_people = tracker.track(frame, device=settings.inference_device)
        annotated_frame = frame.copy()

        for tp in tracked_people:
            if saved >= args.max_samples:
                break

            bb = tp.bbox
            h, w = frame.shape[:2]
            x1, y1 = max(0, int(bb.x1)), max(0, int(bb.y1))
            x2, y2 = min(w, int(bb.x2)), min(h, int(bb.y2))
            if x2 <= x1 or y2 <= y1:
                continue

            crop_bgr = frame[y1:y2, x1:x2]  # item 2/3: exact pixels used as the crop
            crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
            crop_pil = Image.fromarray(crop_rgb)  # item 4: this is literally what BehaviorClassifier receives

            # item 4: basic pixel stats to catch a degenerate/corrupt crop
            gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
            mean_brightness = float(np.mean(gray))
            std_brightness = float(np.std(gray))

            prediction = classifier.classify_crop(crop_pil, device=settings.inference_device)

            pose_evidence = pose_behavior_tracker.compute(
                track_id=tp.track_id, keypoints_xy=tp.keypoints_xy, keypoints_confidence=None,
                timestamp=frame_index / fps,
            )
            fusion = None
            if prediction is not None:
                fusion = fuse_behavior(prediction.label, prediction.confidence, pose_evidence)

            crop_filename = f"frame{frame_index:06d}_track{tp.track_id}.jpg"
            crop_pil.save(crops_dir / crop_filename, quality=90)

            # draw this person's box + track id on the shared annotated frame
            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            label = f"T{tp.track_id}"
            if prediction is not None:
                label += f" {prediction.label.value} {prediction.confidence:.2f}"
            cv2.putText(annotated_frame, label, (x1, max(0, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

            entry = {
                "crop_file": str((crops_dir / crop_filename).as_posix()),
                "frame_index": frame_index,
                "track_id": tp.track_id,
                "pose_bbox_xyxy": [round(bb.x1, 1), round(bb.y1, 1), round(bb.x2, 1), round(bb.y2, 1)],
                "pose_confidence": round(tp.confidence, 4),
                "keypoint_count": len(tp.keypoints_xy) if tp.keypoints_xy else 0,
                "crop_width_px": x2 - x1,
                "crop_height_px": y2 - y1,
                "crop_mean_brightness": round(mean_brightness, 2),
                "crop_std_brightness": round(std_brightness, 2),
                "cba_imgsz_param": classifier.image_size,
                "cba_class_names": cba_class_names,
                "cba_top1_class": prediction.label.value if prediction else None,
                "cba_top1_confidence": round(prediction.confidence, 4) if prediction else None,
                "pose_evidence": {
                    "wrist_above_shoulder": pose_evidence.wrist_above_shoulder,
                    "head_down_score": pose_evidence.head_down_score,
                    "yaw_deg": pose_evidence.yaw_deg,
                    "pitch_deg": pose_evidence.pitch_deg,
                    "movement_px_per_sec": pose_evidence.movement_px_per_sec,
                    "low_movement": pose_evidence.low_movement,
                    "visible_keypoint_count": pose_evidence.visible_keypoint_count,
                },
                "fusion_agreement": fusion.agreement.value if fusion else None,
                "fusion_evidence_used": fusion.evidence_used if fusion else None,
                "fused_confidence": round(fusion.fused_confidence, 4) if fusion and fusion.fused_confidence is not None else None,
            }
            manifest.append(entry)
            saved += 1

            print(f"  [{saved}/{args.max_samples}] frame={frame_index} track={tp.track_id} "
                  f"crop={x2-x1}x{y2-y1}px brightness_mean={mean_brightness:.1f} "
                  f"-> CBA: {entry['cba_top1_class']} ({entry['cba_top1_confidence']}) "
                  f"| fusion: {entry['fusion_agreement']}")

        frame_annotated_path = frames_dir / f"frame{frame_index:06d}.jpg"
        cv2.imwrite(str(frame_annotated_path), annotated_frame)

        frame_index += 1

    cap.release()

    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps({
        "video_path": str(video_path),
        "cba_class_names": cba_class_names,
        "cba_imgsz_param": classifier.image_size,
        "samples": manifest,
    }, indent=2, default=str))

    print(f"\n{'=' * 78}")
    print(f"Saved {saved} crop(s) to: {crops_dir}")
    print(f"Saved corresponding annotated frames to: {frames_dir}")
    print(f"Full manifest (all 7 diagnostic items per sample): {manifest_path}")
    print("\nOpen a few files in crops/ next to their annotated_frames/ counterpart and")
    print("compare against cba_top1_class in manifest.json — that's the fastest way to")
    print("confirm items 1-3 (real prediction / correct coordinates / correct person)")
    print("by eye.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
