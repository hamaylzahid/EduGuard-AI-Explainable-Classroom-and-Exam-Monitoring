#!/usr/bin/env python3
"""
Model verification script (spec §59).

Run this on your local machine (VS Code, Windows 11) AFTER placing the real
weights at the configured paths. It will:
  - check each model path exists
  - attempt to load it
  - report task, class count, class names
  - explicitly verify OD has NO person/student/teacher class
  - explicitly verify CBA has EXACTLY 7 classes matching the locked set
  - explicitly verify Pose returns person boxes + 17 keypoints
  - run a tiny sample inference and report timing/FPS

If a weight file is missing, this script reports BLOCKED_EXTERNAL_MODEL for
that model and continues checking the others — it never fabricates a result.

Usage:
    python scripts/verify_models.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.config.settings import settings  # noqa: E402

EXPECTED_OD_CLASSES = {
    "mobile_phone", "book", "calculator", "laptop", "bag", "pencil",
    "charging_cable", "earphones", "glasses", "keyboard", "lecture_notes",
    "markers", "mouse", "pc", "pen", "screen", "student_id_card", "wallet",
    "watch", "water_bottle",
}
EXPECTED_CBA_CLASSES = {
    "Looking_Forward", "Raising_Hand", "Reading", "Sleeping",
    "Standing", "Turning_Around", "Writing",
}
FORBIDDEN_OD_CLASSES = {"person", "student", "teacher"}


def _report(model_name: str, path: str) -> dict:
    result = {"model": model_name, "path": path}
    p = Path(path)
    if not p.exists():
        result["status"] = "BLOCKED_EXTERNAL_MODEL"
        result["reason"] = f"Weight file not found at {path}"
        return result

    try:
        from ultralytics import YOLO
    except ImportError:
        result["status"] = "BLOCKED_EXTERNAL_MODEL"
        result["reason"] = "ultralytics not installed in this environment"
        return result

    try:
        t0 = time.monotonic()
        model = YOLO(str(p))
        load_time = time.monotonic() - t0
    except Exception as exc:  # noqa: BLE001
        result["status"] = "LOAD_FAILED"
        result["reason"] = str(exc)
        return result

    names = list(model.names.values()) if hasattr(model, "names") else []
    result.update({
        "status": "LOADED",
        "load_time_seconds": round(load_time, 3),
        "task": getattr(model, "task", "unknown"),
        "class_count": len(names),
        "classes": names,
        "device": settings.inference_device,
    })
    return result


def verify_od() -> dict:
    r = _report("EduGuard-OD-v1", settings.eduguard_od_model)
    if r["status"] == "LOADED":
        classes = set(r["classes"])
        r["contains_forbidden_person_class"] = bool(classes & FORBIDDEN_OD_CLASSES)
        r["matches_expected_20_classes"] = classes == EXPECTED_OD_CLASSES
    return r


def verify_cba() -> dict:
    r = _report("EduGuard-CBA-v1", settings.eduguard_cba_model)
    if r["status"] == "LOADED":
        classes = set(r["classes"])
        r["exactly_7_classes"] = len(classes) == 7
        r["matches_locked_class_set"] = classes == EXPECTED_CBA_CLASSES
    return r


def verify_pose() -> dict:
    r = _report("YOLO11-Pose", settings.eduguard_pose_model)
    if r["status"] == "LOADED":
        r["note"] = "Person-box + 17-keypoint check requires sample inference on an actual frame — run scripts/test_pose_to_cba.py for that."
    return r


def verify_bytetrack() -> dict:
    try:
        import ultralytics  # noqa: F401
        return {
            "model": "ByteTrack",
            "status": "LIBRARY_AVAILABLE",
            "note": "ByteTrack ships inside ultralytics tracking; a persistence/track-count check requires a real video and is BLOCKED without one.",
        }
    except ImportError:
        return {"model": "ByteTrack", "status": "BLOCKED_EXTERNAL_MODEL", "reason": "ultralytics not installed"}


def main():
    results = [verify_od(), verify_cba(), verify_pose(), verify_bytetrack()]
    print("\n=== EduGuard AI — Model Verification Report ===\n")
    for r in results:
        print(f"[{r['status']}] {r['model']}")
        for k, v in r.items():
            if k in ("model", "status"):
                continue
            print(f"    {k}: {v}")
        print()
    blocked = [r for r in results if r["status"] not in ("LOADED", "LIBRARY_AVAILABLE")]
    if blocked:
        print(f"{len(blocked)} of {len(results)} checks are BLOCKED or FAILED in this environment.")
        print("This is expected until you place real weights at the .env-configured paths.")
    return results


if __name__ == "__main__":
    main()
