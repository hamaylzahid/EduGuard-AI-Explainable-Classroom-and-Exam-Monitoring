"""
Ground-truth evaluation (architecture-direction §25). Compares predicted
per-frame labels against manually-defined ground-truth intervals and
reports real metrics — never a claimed accuracy without this comparison
actually being run.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List


@dataclass
class GroundTruthInterval:
    track_id: str
    start_frame: int
    end_frame: int  # inclusive
    label: str


@dataclass
class EvaluationResult:
    overall_accuracy: float
    per_label_precision: Dict[str, float]
    per_label_recall: Dict[str, float]
    per_label_f1: Dict[str, float]
    confusion_matrix: Dict[str, Dict[str, int]]  # confusion_matrix[true_label][predicted_label] = count
    total_frames_evaluated: int


def _ground_truth_label_for_frame(intervals: List[GroundTruthInterval], track_id: str, frame_index: int) -> str | None:
    for interval in intervals:
        if interval.track_id == track_id and interval.start_frame <= frame_index <= interval.end_frame:
            return interval.label
    return None


def evaluate(
    predictions: Dict[str, Dict[int, str]],  # track_id -> {frame_index: predicted_label}
    ground_truth: List[GroundTruthInterval],
) -> EvaluationResult:
    """Score every annotated frame, including missed detections.

    Unannotated frames are excluded. Missing predictions are explicit errors;
    otherwise a detector could get perfect accuracy by detecting only easy frames.
    """
    confusion: Dict[str, Dict[str, int]] = {}
    correct = total = 0
    truth = {}
    for interval in ground_truth:
        if interval.end_frame < interval.start_frame:
            raise ValueError("Ground-truth interval ends before it starts")
        for frame_index in range(interval.start_frame, interval.end_frame + 1):
            key = (interval.track_id, frame_index)
            if key in truth and truth[key] != interval.label:
                raise ValueError("Conflicting ground-truth labels for the same track/frame")
            truth[key] = interval.label
    for (track_id, frame_index), true_label in truth.items():
        predicted_label = predictions.get(track_id, {}).get(frame_index, "Missing Detection")
        total += 1
        confusion.setdefault(true_label, {})
        confusion[true_label][predicted_label] = confusion[true_label].get(predicted_label, 0) + 1
        correct += predicted_label == true_label

    all_labels = set(confusion.keys())
    for row in confusion.values():
        all_labels.update(row.keys())

    precision: Dict[str, float] = {}
    recall: Dict[str, float] = {}
    f1: Dict[str, float] = {}
    for label in all_labels:
        true_positive = confusion.get(label, {}).get(label, 0)
        predicted_positive = sum(confusion.get(t, {}).get(label, 0) for t in confusion)
        actual_positive = sum(confusion.get(label, {}).values())

        p = (true_positive / predicted_positive) if predicted_positive > 0 else 0.0
        r = (true_positive / actual_positive) if actual_positive > 0 else 0.0
        f = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0

        precision[label] = round(p, 4)
        recall[label] = round(r, 4)
        f1[label] = round(f, 4)

    return EvaluationResult(
        overall_accuracy=round(correct / total, 4) if total > 0 else 0.0,
        per_label_precision=precision,
        per_label_recall=recall,
        per_label_f1=f1,
        confusion_matrix=confusion,
        total_frames_evaluated=total,
    )
