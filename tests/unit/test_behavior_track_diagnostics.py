from backend.behavior.track_diagnostics import TrackCoverageDiagnostics


def test_full_coverage_reported_correctly():
    diag = TrackCoverageDiagnostics()
    for i in range(10):
        diag.ingest("t1", i, (100.0, 100.0))
    report = diag.coverage_report(total_frames_read=10)
    r = report["t1"]
    assert r.first_frame == 0
    assert r.last_frame == 9
    assert r.frames_observed == 10
    assert r.coverage_pct_of_video == 100.0
    assert r.gap_count == 0


def test_gaps_detected_correctly():
    diag = TrackCoverageDiagnostics()
    for i in [0, 1, 2, 7, 8, 9]:  # gap between 2 and 7
        diag.ingest("t1", i, (0.0, 0.0))
    report = diag.coverage_report(total_frames_read=10)
    r = report["t1"]
    assert r.gap_count == 1
    assert r.gaps[0] == (7, 4)  # resumes at frame 7, missing 3,4,5,6 = 4 frames


def test_candidate_switch_flagged_when_close_in_space_and_time():
    diag = TrackCoverageDiagnostics()
    diag.ingest("A", 0, (100.0, 100.0))
    diag.ingest("A", 5, (105.0, 102.0))  # A ends near here
    diag.ingest("B", 8, (110.0, 105.0))  # B starts close by, 3 frames later
    diag.ingest("B", 12, (110.0, 105.0))
    candidates = diag.compute_candidate_switches(max_gap_frames=15, max_centroid_distance_px=150.0)
    assert any(c["ending_track"] == "A" and c["starting_track"] == "B" for c in candidates)


def test_no_candidate_switch_when_too_far_apart():
    diag = TrackCoverageDiagnostics()
    diag.ingest("A", 0, (0.0, 0.0))
    diag.ingest("A", 5, (0.0, 0.0))
    diag.ingest("B", 8, (5000.0, 5000.0))  # far away
    candidates = diag.compute_candidate_switches(max_gap_frames=15, max_centroid_distance_px=150.0)
    assert candidates == []


def test_no_candidate_switch_when_gap_too_large():
    diag = TrackCoverageDiagnostics()
    diag.ingest("A", 0, (0.0, 0.0))
    diag.ingest("A", 5, (0.0, 0.0))
    diag.ingest("B", 50, (0.0, 0.0))  # same spot, but way later
    candidates = diag.compute_candidate_switches(max_gap_frames=15, max_centroid_distance_px=150.0)
    assert candidates == []
