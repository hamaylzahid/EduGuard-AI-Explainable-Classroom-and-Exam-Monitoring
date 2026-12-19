"""Aggregate real pipeline timing JSON records into a Markdown report.

Input is a JSON array or JSONL file containing decode_ms, pose_ms,
object_detection_ms/object_ms, tracking_ms, behavior_ms, database_ms,
annotation_ms, encoding_ms, total_ms, processing_fps, and profile.
"""
from __future__ import annotations
import argparse, json, statistics
from pathlib import Path

FIELDS = ["decode_ms", "pose_ms", "object_detection_ms", "tracking_ms", "behavior_ms", "database_ms", "annotation_ms", "encoding_ms", "total_ms", "processing_fps"]

def load(path: Path):
    text = path.read_text(encoding="utf-8").strip()
    if not text: return []
    data = json.loads(text) if text.startswith("[") else [json.loads(line) for line in text.splitlines() if line.strip()]
    return data if isinstance(data, list) else [data]

def main():
    parser = argparse.ArgumentParser(); parser.add_argument("input", type=Path); parser.add_argument("-o", "--output", type=Path, default=Path("evaluation/reports/performance.md")); args = parser.parse_args()
    rows = load(args.input); args.output.parent.mkdir(parents=True, exist_ok=True)
    lines = ["# EduGuard AI performance report", "", f"Samples: **{len(rows)}**", "", "| Profile | Samples | " + " | ".join(FIELDS) + " |", "|---|---:|" + "---:|" * len(FIELDS)]
    for profile in sorted({r.get("profile", "unknown") for r in rows}):
        subset = [r for r in rows if r.get("profile", "unknown") == profile]
        vals = [statistics.mean(float(r.get(f, 0) or 0) for r in subset) for f in FIELDS]
        lines.append("| " + profile + " | " + str(len(subset)) + " | " + " | ".join(f"{v:.2f}" for v in vals) + " |")
    lines += ["", "These are measured values from the supplied runs. The report does not claim one profile is best without representative videos."]
    args.output.write_text("\n".join(lines) + "\n", encoding="utf-8")

if __name__ == "__main__": main()
