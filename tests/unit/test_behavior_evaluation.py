from backend.behavior.evaluation import GroundTruthInterval, evaluate


def test_perfect_predictions_yield_accuracy_1():
    gt = [GroundTruthInterval(track_id="t1", start_frame=0, end_frame=9, label="Focused")]
    predictions = {"t1": {i: "Focused" for i in range(10)}}
    result = evaluate(predictions, gt)
    assert result.overall_accuracy == 1.0
    assert result.per_label_precision["Focused"] == 1.0
    assert result.per_label_recall["Focused"] == 1.0


def test_frames_without_ground_truth_are_not_scored():
    gt = [GroundTruthInterval(track_id="t1", start_frame=0, end_frame=4, label="Focused")]
    predictions = {"t1": {i: "Focused" for i in range(10)}}  # frames 5-9 have no ground truth
    result = evaluate(predictions, gt)
    assert result.total_frames_evaluated == 5  # only frames 0-4 scored


def test_confusion_matrix_and_metrics_for_mixed_predictions():
    gt = [
        GroundTruthInterval(track_id="t1", start_frame=0, end_frame=4, label="Focused"),
        GroundTruthInterval(track_id="t1", start_frame=5, end_frame=9, label="Looking Away"),
    ]
    predictions = {"t1": {
        **{i: "Focused" for i in range(4)},       # frames 0-3 correct
        4: "Looking Away",                          # frame 4 wrong (predicted Looking Away, true Focused)
        **{i: "Looking Away" for i in range(5, 10)},  # frames 5-9 correct
    }}
    result = evaluate(predictions, gt)
    assert result.total_frames_evaluated == 10
    assert result.confusion_matrix["Focused"]["Focused"] == 4
    assert result.confusion_matrix["Focused"]["Looking Away"] == 1
    assert result.confusion_matrix["Looking Away"]["Looking Away"] == 5
    assert result.per_label_recall["Focused"] == 0.8  # 4/5
    assert result.per_label_precision["Looking Away"] == round(5 / 6, 4)  # 5 correct out of 6 predicted


def test_no_ground_truth_at_all_returns_zero_evaluated():
    predictions = {"t1": {0: "Focused"}}
    result = evaluate(predictions, ground_truth=[])
    assert result.total_frames_evaluated == 0
    assert result.overall_accuracy == 0.0


def test_missing_predictions_count_as_misses_not_perfect_accuracy():
    gt = [GroundTruthInterval(track_id="t1", start_frame=0, end_frame=9, label="Writing")]
    result = evaluate({"t1": {0: "Writing"}}, gt)
    assert result.total_frames_evaluated == 10
    assert result.overall_accuracy == .1
    assert result.per_label_recall["Writing"] == .1
    assert result.confusion_matrix["Writing"]["Missing Detection"] == 9
