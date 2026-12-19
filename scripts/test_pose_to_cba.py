"""
CBA-on-Pose-crop integration verification (spec §60).

IMPORTANT CORRECTION vs. your prior verification script:
Your `verify_real_weights.py` looked for `student`/`teacher` labels in
EduGuard-OD-v1's output to build crops for CBA. That produced
`OD_NO_PERSON_CANDIDATES` — which is EXPECTED and CORRECT, not a failure.
OD-v1 genuinely has no person class by design (confirmed again by your own
run: `od_person_labels_present: false`). Per the locked architecture
(spec §3-4), the person detector is YOLO11-Pose, not OD. This script fixes
that: it gets person boxes from Pose, crops them, and classifies the crops
with CBA. THIS is the real, correct integration test.

Usage:
    python scripts/test_pose_to_cba.py --image path/to/frame.jpg
    python scripts/test_pose_to_cba.py --dir path/to/samples/

Requires (all local, per your .env):
    EDUGUARD_POSE_MODEL, EDUGUARD_CBA_MODEL

Does NOT modify, retrain, or overwrite any weights. Verification only.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.config.settings import settings  # noqa: E402

CBA_IMAGE_SIZE = 224
EXPECTED_CBA_CLASSES = {
    "Looking_Forward", "Raising_Hand", "Reading",
    "Sleeping", "Standing", "Turning_Around", "Writing",
}


def crop_from_bbox(image, bbox, width, height):
    from PIL import Image  # noqa: F401 (image is already a PIL image from ultralytics plot source)
    x1, y1, x2, y2 = bbox
    x1 = max(0, min(int(x1), width - 1))
    y1 = max(0, min(int(y1), height - 1))
    x2 = max(0, min(int(x2), width))
    y2 = max(0, min(int(y2), height))
    if x2 <= x1 or y2 <= y1:
        return None
    return image.crop((x1, y1, x2, y2))


def run(image_paths: list[Path]) -> dict[str, Any]:
    try:
        from ultralytics import YOLO
        from PIL import Image
    except ImportError as exc:
        return {"status": "BLOCKED_EXTERNAL_MODEL", "reason": f"missing dependency: {exc}"}

    pose_path = Path(settings.eduguard_pose_model)
    cba_path = Path(settings.eduguard_cba_model)

    if not pose_path.exists():
        return {"status": "BLOCKED_EXTERNAL_MODEL", "reason": f"Pose weights not found at {pose_path}"}
    if not cba_path.exists():
        return {"status": "BLOCKED_EXTERNAL_MODEL", "reason": f"CBA weights not found at {cba_path}"}

    pose_model = YOLO(str(pose_path))
    cba_model = YOLO(str(cba_path))

    cba_classes = cba_model.names if isinstance(cba_model.names, dict) else dict(enumerate(cba_model.names))
    cba_class_set = set(cba_classes.values())
    if cba_class_set != EXPECTED_CBA_CLASSES:
        print(f"[WARNING] CBA class set does not match expected 7 classes: {cba_class_set}")

    records = []
    total_persons = 0
    total_classified = 0

    for img_path in image_paths:
        print(f"\n--- {img_path.name} ---")
        pose_results = pose_model.predict(source=str(img_path), verbose=False, device=settings.inference_device)
        image = Image.open(img_path).convert("RGB")
        width, height = image.size

        for result in pose_results:
            boxes = getattr(result, "boxes", None)
            keypoints = getattr(result, "keypoints", None)
            if boxes is None:
                continue
            xyxy = boxes.xyxy.detach().cpu().tolist()
            confs = boxes.conf.detach().cpu().tolist()
            print(f"  Pose detected {len(xyxy)} person(s)")

            for i, bbox in enumerate(xyxy):
                total_persons += 1
                crop = crop_from_bbox(image, bbox, width, height)
                if crop is None:
                    continue
                kp_count = None
                if keypoints is not None:
                    try:
                        kp_count = int(keypoints.xy[i].shape[0])
                    except Exception:
                        kp_count = None

                start = time.perf_counter()
                cba_results = cba_model.predict(source=crop, imgsz=CBA_IMAGE_SIZE, verbose=False, device=settings.inference_device)
                elapsed = time.perf_counter() - start

                probs = getattr(cba_results[0], "probs", None) if cba_results else None
                record = {
                    "image": str(img_path),
                    "person_index": i,
                    "pose_bbox": [round(float(v), 2) for v in bbox],
                    "pose_confidence": round(float(confs[i]), 4),
                    "keypoint_count": kp_count,
                    "cba_inference_seconds": round(elapsed, 4),
                }
                if probs is not None:
                    top1 = int(probs.top1)
                    record["cba_top1_class"] = cba_classes.get(top1, str(top1))
                    record["cba_top1_probability"] = round(float(probs.top1conf), 4)
                    total_classified += 1
                    print(f"    Person {i}: bbox={record['pose_bbox']} -> CBA: {record['cba_top1_class']} ({record['cba_top1_probability']:.3f})")
                else:
                    record["cba_top1_class"] = None
                    print(f"    Person {i}: CBA returned no probs")
                records.append(record)

    status = "REAL_INTEGRATION_PASS" if total_classified > 0 else "NO_SUCCESSFUL_CLASSIFICATIONS"
    return {
        "status": status,
        "total_persons_detected_by_pose": total_persons,
        "total_successful_cba_classifications": total_classified,
        "cba_classes": sorted(cba_class_set),
        "records": records,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=str, help="single image path")
    parser.add_argument("--dir", type=str, help="directory of images")
    args = parser.parse_args()

    paths: list[Path] = []
    if args.image:
        paths = [Path(args.image)]
    elif args.dir:
        d = Path(args.dir)
        paths = [p for p in d.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}][:10]
    else:
        for candidate in ["./samples", "./test_data", "./data/samples"]:
            d = Path(candidate)
            if d.exists():
                paths = [p for p in d.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"}][:5]
                if paths:
                    break

    if not paths:
        print("No sample images found or specified. Use --image or --dir.")
        sys.exit(1)

    result = run(paths)
    print("\n=== RESULT ===")
    print(json.dumps({k: v for k, v in result.items() if k != "records"}, indent=2))

    out_path = Path("./pose_to_cba_verification_report.json")
    out_path.write_text(json.dumps(result, indent=2, default=str))
    print(f"\nFull report saved to {out_path}")


if __name__ == "__main__":
    main()
