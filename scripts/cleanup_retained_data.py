"""Remove expired private media according to configured retention windows.

Run this from a scheduled task after reviewing the retention policy. Database
rows are retained for audit; only uploaded/evidence media files are removed.
"""
from __future__ import annotations
import argparse, time
from pathlib import Path
from backend.config.settings import settings

def remove_old(root: Path, days: int, dry_run: bool) -> int:
    if not root.exists(): return 0
    cutoff = time.time() - max(0, days) * 86400
    count = 0
    for path in root.rglob("*"):
        if path.is_file() and path.stat().st_mtime < cutoff:
            count += 1
            if not dry_run: path.unlink(missing_ok=True)
    return count

def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--dry-run", action="store_true"); args = parser.parse_args()
    roots = [(Path(settings.upload_dir), settings.video_retention_days), (Path(settings.evidence_dir), settings.video_retention_days), (Path("data/attendance_uploads"), settings.video_retention_days)]
    total = sum(remove_old(root, days, args.dry_run) for root, days in roots)
    print(f"{'Would remove' if args.dry_run else 'Removed'} {total} expired private media files")

if __name__ == "__main__": main()
