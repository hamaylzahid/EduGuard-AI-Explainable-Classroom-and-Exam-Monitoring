import pytest
from types import SimpleNamespace
from backend.behavior.extended_rules import ExtendedBehaviorEngine, ExtendedRuleConfig
from backend.behavior.geometry import compute_standing, compute_yaw
from backend.behavior.pose_primary import PosePrimaryBehaviorEngine
from backend.behavior.schema import FrameEvidence, PoseBehaviorLabel as Label
from backend.behavior.temporal_risk import PoseTemporalRiskTracker
from backend.inference.association import associate_objects_to_persons
from backend.inference.schemas import BoundingBox, SessionMode


def kps():
    return [(100, 50), (95, 45), (105, 45), (90, 50), (110, 50),
            (80, 100), (120, 100), (75, 130), (125, 130),
            (80, 150), (120, 150), (80, 180), (120, 180),
            (80, 240), (120, 240), (80, 300), (120, 300)]


def evidence(**changes):
    values = dict(frame_index=0, timestamp=0, track_id="1", raw_yaw_deg=0,
                  head_height=1.25, stable_label=Label.FOCUSED,
                  head_down=True, writing_evidence=False,
                  left_wrist_active_ratio=0, right_wrist_active_ratio=0)
    values.update(changes)
    return FrameEvidence(**values)


def obj(name, bbox=None):
    return SimpleNamespace(object_class=name, confidence=.9,
                           bbox=bbox or BoundingBox(x1=75,y1=145,x2=90,y2=165))


@pytest.mark.parametrize("mode", list(SessionMode))
@pytest.mark.parametrize("label", list(Label))
def test_policy_matrix(mode, label):
    tracker = PoseTemporalRiskTracker()
    for ts in range(100):
        result = tracker.ingest("1", ts, label, mode=mode, cba_behavior="Sleeping",
                                using_laptop=True, earphones_present=True)
        assert result.level.value == ("UNCERTAIN" if label == Label.INSUFFICIENT_EVIDENCE else "LOW")
    phone = tracker.ingest("1", 101, label, mode=mode, mobile_phone_detected=True)
    assert phone.level.value == "HIGH"
    assert .60 <= phone.score < .85
    turn = tracker.ingest("1", 102, label, mode=mode, turning_around=True)
    expected = "HIGH" if mode == SessionMode.EXAM_MODE else ("UNCERTAIN" if label == Label.INSUFFICIENT_EVIDENCE else "LOW")
    assert turn.level.value == expected


def test_speculative_phone_flag_is_not_detection():
    assert PoseTemporalRiskTracker().ingest("1", 0, Label.FOCUSED,
        possible_mobile_phone_use=True).level.value == "LOW"


def test_missing_pose_breaks_yaw_sequence():
    engine = PosePrimaryBehaviorEngine()
    points = kps(); points[0] = (160, 50)
    for i in range(4):
        engine.process("1", points, None, i, i)
    engine.process("1", None, None, 4, 4)
    assert not engine.process("1", points, None, 5, 5).looking_away_evidence


def test_keypoint_confidence_is_enforced():
    confidence = [1.] * 17; confidence[0] = .1
    assert compute_yaw(kps(), confidence) is None
    assert compute_yaw(kps(), [1.]) is None


def test_standing_requires_real_extended_legs_and_resets_when_missing():
    assert compute_standing(kps()) is True
    seated = kps(); seated[13] = (140, 180); seated[15] = (140, 240)
    assert compute_standing(seated) is False
    assert compute_standing(kps()[:13]) is None
    engine = ExtendedBehaviorEngine(ExtendedRuleConfig(standing_persistence_frames=2))
    assert not engine.process_track("1", evidence(), kps(), None, []).standing
    assert engine.process_track("1", evidence(), kps(), None, []).standing
    assert not engine.process_track("1", evidence(), kps()[:13], None, []).standing


def test_stationary_reading_is_not_sleeping_and_unknown_wrists_are_not_reading():
    engine = ExtendedBehaviorEngine()
    for _ in range(25):
        result = engine.process_track("1", evidence(), kps(), None, [obj("book")])
    assert result.reading and not result.sleeping
    for _ in range(25):
        result = engine.process_track("2", evidence(left_wrist_active_ratio=None,
            right_wrist_active_ratio=None), kps(), None, [obj("book")])
    assert not result.reading and not result.sleeping


def test_sleeping_requires_both_known_idle_wrists_and_persistence():
    engine = ExtendedBehaviorEngine()
    for _ in range(19):
        assert not engine.process_track("1", evidence(), kps(), None, []).sleeping
    assert engine.process_track("1", evidence(), kps(), None, []).sleeping


def test_all_associated_phones_checked_and_cache_does_not_confirm_usage():
    engine = ExtendedBehaviorEngine()
    objects = [obj("mobile_phone", BoundingBox(x1=400,y1=400,x2=410,y2=420)), obj("mobile_phone")]
    for _ in range(20):
        assert not engine.process_track("1", evidence(), kps(), None, objects, objects_fresh=False).using_mobile_phone
    for _ in range(5):
        result = engine.process_track("1", evidence(), kps(), None, objects)
    assert result.using_mobile_phone


def test_raise_turn_laptop_and_object_handling():
    points = kps(); points[9] = (80, 90)
    engine = ExtendedBehaviorEngine()
    for _ in range(10):
        result = engine.process_track("1", evidence(raw_yaw_deg=25), points, None, [obj("laptop"), obj("pen")])
    assert result.raising_hand and result.turning_around and result.using_laptop and result.object_interaction
    result = engine.process_track("1", evidence(raw_yaw_deg=0), kps(), None, [])
    assert not result.turning_around and not result.raising_hand and not result.using_laptop


def test_interaction_uses_feasible_yaw_and_breaks_when_partner_disappears():
    engine = ExtendedBehaviorEngine()
    tracks = {"a": {"bbox": BoundingBox(x1=0,y1=0,x2=100,y2=200), "yaw_deg":25},
              "b": {"bbox": BoundingBox(x1=120,y1=0,x2=220,y2=200), "yaw_deg":-25}}
    from backend.behavior.extended_rules import SecondaryBehaviors
    for _ in range(8):
        results = {tid: SecondaryBehaviors() for tid in tracks}
        engine.evaluate_interactions(tracks, results)
    assert results["a"].peer_interaction and results["b"].peer_interaction
    results = {"a": SecondaryBehaviors()}
    engine.evaluate_interactions({"a":tracks["a"]}, results)
    assert not results["a"].peer_interaction


def test_phone_attribution_rejects_ambiguous_and_distant_people():
    box = BoundingBox(x1=0,y1=0,x2=100,y2=200)
    phone = obj("mobile_phone", BoundingBox(x1=45,y1=90,x2=55,y2=110))
    assert associate_objects_to_persons([phone], {"a":box,"b":box},250) == {"a":[],"b":[]}
    assert associate_objects_to_persons([phone], {"a":box},250)["a"] == [phone]
    distant = obj("mobile_phone", BoundingBox(x1=200,y1=90,x2=210,y2=110))
    assert not associate_objects_to_persons([distant], {"a":box},250)["a"]


def test_occluded_wrists_do_not_reuse_old_motion():
    engine = PosePrimaryBehaviorEngine()
    for i in range(8):
        points = kps(); points[9] = (80+i*3,150)
        engine.process("1",points,None,i,i*.1)
    points = kps(); points[9] = points[10] = None
    result = engine.process("1",points,None,8,.8)
    assert result.left_wrist_active_ratio is None
    assert result.right_wrist_active_ratio is None


def test_visible_hand_can_be_raised_when_face_is_occluded():
    engine = ExtendedBehaviorEngine()
    points = kps(); points[0] = None; points[9] = (80,70)
    ev = evidence(raw_yaw_deg=None,head_height=None,stable_label=Label.INSUFFICIENT_EVIDENCE)
    for _ in range(2):
        result = engine.process_track("1",ev,points,None,[])
    assert result.insufficient_evidence and result.raising_hand
    assert not result.reading and not result.sleeping and not result.turning_around


def test_writing_is_not_hidden_by_pen_handling():
    from backend.services.frame_annotation import format_canonical_behavior
    assert format_canonical_behavior("Writing", {"object_interaction": True}) == "Writing"


def test_phone_usage_resets_when_fresh_wrist_moves_away_from_cached_object():
    engine = ExtendedBehaviorEngine()
    for _ in range(5):
        result = engine.process_track("1",evidence(),kps(),None,[obj("mobile_phone")])
    assert result.using_mobile_phone
    points = kps(); points[9] = (300,300); points[10] = (350,300)
    result = engine.process_track("1",evidence(),points,None,[obj("mobile_phone")],objects_fresh=False)
    assert result.mobile_phone_detected and not result.using_mobile_phone


def test_turning_threshold_tracks_primary_yaw_configuration():
    engine = ExtendedBehaviorEngine(ExtendedRuleConfig(primary_yaw_threshold_deg=20))
    for _ in range(12):
        assert not engine.process_track("1",evidence(raw_yaw_deg=30),kps(),None,[]).turning_around
    for _ in range(10):
        result = engine.process_track("1",evidence(raw_yaw_deg=33),kps(),None,[])
    assert result.turning_around


def test_group_interaction_requires_two_confirmed_partners():
    from backend.behavior.extended_rules import SecondaryBehaviors
    engine = ExtendedBehaviorEngine()
    tracks = {"a": {"bbox":BoundingBox(x1=0,y1=0,x2=100,y2=200),"yaw_deg":25},
              "b": {"bbox":BoundingBox(x1=120,y1=0,x2=220,y2=200),"yaw_deg":-25},
              "c": {"bbox":BoundingBox(x1=200,y1=0,x2=300,y2=200),"yaw_deg":-25}}
    for _ in range(8):
        results = {tid:SecondaryBehaviors() for tid in tracks}
        engine.evaluate_interactions(tracks,results)
    assert results["a"].group_interaction and not results["a"].peer_interaction
    assert results["b"].peer_interaction and results["c"].peer_interaction


def test_tracker_preserves_model_keypoint_confidences():
    from unittest.mock import MagicMock
    import numpy as np
    from backend.inference.tracking import PersonTracker
    model = MagicMock()
    result = MagicMock()
    result.boxes.xyxy.detach().cpu().tolist.return_value = [[40,20,180,320]]
    result.boxes.conf.detach().cpu().tolist.return_value = [.9]
    result.boxes.id.detach().cpu().tolist.return_value = [1]
    result.keypoints.xy.__getitem__.return_value.detach().cpu().tolist.return_value = kps()
    conf = [.9]*17; conf[0] = .1
    result.keypoints.conf.__getitem__.return_value.detach().cpu().tolist.return_value = conf
    model.track.return_value = [result]
    person = PersonTracker(model).track(np.zeros((350,350,3),dtype=np.uint8))[0]
    assert person.keypoints_confidence == conf
    assert compute_yaw(person.keypoints_xy,person.keypoints_confidence) is None
