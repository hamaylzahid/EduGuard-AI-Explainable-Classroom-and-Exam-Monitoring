"""
Associates full-frame OD object detections with tracked persons.

The centroid-distance strategy is PROPOSED and carried over from the
prototype heuristic — never claim it's validated (spec §12, §19).
"""
from __future__ import annotations

import math
from typing import List, Optional, Tuple

from backend.inference.object_detection import ObjectDetection
from backend.inference.schemas import BoundingBox


def _centroid(bbox: BoundingBox) -> Tuple[float, float]:
    return (bbox.x1 + bbox.x2) / 2.0, (bbox.y1 + bbox.y2) / 2.0


def _distance(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _point_to_bbox_distance(point: Tuple[float, float], bbox: BoundingBox) -> float:
    px, py = point
    dx = max(bbox.x1 - px, 0.0, px - bbox.x2)
    dy = max(bbox.y1 - py, 0.0, py - bbox.y2)
    return math.hypot(dx, dy)


def associate_objects_to_persons(
    objects: List[ObjectDetection],
    person_bboxes: dict[str, BoundingBox],  # track_id -> bbox
    max_distance_px: float,
) -> dict[str, List[ObjectDetection]]:
    """Centroid-and-boundary distance association. Returns track_id -> objects.
    An object inside or within max_distance_px of a person's bounding box is
    associated with the nearest person track. An object with no person within
    max_distance_px is dropped (unassociated objects are not reported as owned
    by anyone — spec §19 forbids implying ownership without evidence)."""
    result: dict[str, List[ObjectDetection]] = {tid: [] for tid in person_bboxes}
    for obj in objects:
        obj_centroid = _centroid(obj.bbox)
        candidates = []
        for track_id, bbox in person_bboxes.items():
            edge_dist = _point_to_bbox_distance(obj_centroid, bbox)
            center_dist = _distance(obj_centroid, _centroid(bbox))
            diagonal = math.hypot(bbox.x2-bbox.x1, bbox.y2-bbox.y1)
            if diagonal <= 0:
                continue
            # A fixed 250px radius alone can assign a desk phone to a distant
            # student. Bound phone association by person scale as well.
            limit = min(max_distance_px, 0.25 * diagonal) if obj.object_class == "mobile_phone" else max_distance_px
            if edge_dist > limit:
                continue
            candidates.append((edge_dist, center_dist / diagonal, track_id))
        candidates.sort()
        if not candidates:
            continue
        if obj.object_class == "mobile_phone" and len(candidates) > 1:
            first, second = candidates[:2]
            if abs(first[0] - second[0]) <= 1.0 and abs(first[1] - second[1]) < 0.10:
                continue  # ambiguous attribution: never blame an arbitrary ID
        result[candidates[0][2]].append(obj)
    return result

