import numpy as np
from backend.inference.pose import PoseDetector
from backend.inference.behavior import BehaviorClassifier
from backend.inference.object_detection import ObjectDetector, KNOWN_OD_CLASSES


class FakeTensor:
    def __init__(self, data):
        self._data = data

    def detach(self):
        return self

    def cpu(self):
        return self

    def tolist(self):
        return self._data


class FakeBoxes:
    def __init__(self, xyxy, conf, cls=None):
        self.xyxy = FakeTensor(xyxy)
        self.conf = FakeTensor(conf)
        if cls is not None:
            self.cls = FakeTensor(cls)


class FakeResult:
    def __init__(self, boxes=None, names=None, probs=None):
        self.boxes = boxes
        self.names = names or {}
        self.probs = probs


class FakeModel:
    def __init__(self, results):
        self._results = results

    def predict(self, source, verbose=False, device="cpu", **kwargs):
        return self._results


def test_pose_detector_parses_boxes_without_keypoints():
    boxes = FakeBoxes(xyxy=[[10, 10, 50, 50]], conf=[0.9])
    result = FakeResult(boxes=boxes)
    detector = PoseDetector(FakeModel([result]))
    detections = detector.detect(frame=np.zeros((64,64,3),dtype=np.uint8))
    assert len(detections) == 1
    assert detections[0].confidence == 0.9
    assert detections[0].bbox.x1 == 10


def test_object_detector_parses_known_class():
    boxes = FakeBoxes(xyxy=[[0, 0, 10, 10]], conf=[0.8], cls=[0])
    result = FakeResult(boxes=boxes, names={0: "mobile_phone"})
    detector = ObjectDetector(FakeModel([result]))
    detections = detector.detect(frame=np.zeros((64,64,3),dtype=np.uint8))
    assert len(detections) == 1
    assert detections[0].object_class in KNOWN_OD_CLASSES
    assert detections[0].object_class == "mobile_phone"


def test_object_detector_normalizes_synonyms():
    from backend.inference.object_detection import normalize_object_class
    assert normalize_object_class("cell phone") == "mobile_phone"
    assert normalize_object_class("cell_phone") == "mobile_phone"
    assert normalize_object_class("phone") == "mobile_phone"
    assert normalize_object_class("Mobile Phone") == "mobile_phone"
    assert normalize_object_class("headphones") == "earphones"
    assert normalize_object_class("notes") == "lecture_notes"

    boxes = FakeBoxes(xyxy=[[0, 0, 10, 10]], conf=[0.85], cls=[0])
    result = FakeResult(boxes=boxes, names={0: "cell phone"})
    detector = ObjectDetector(FakeModel([result]))
    detections = detector.detect(frame=np.zeros((64,64,3),dtype=np.uint8))
    assert len(detections) == 1
    assert detections[0].object_class == "mobile_phone"



class FakeProbs:
    def __init__(self, top1, top1conf):
        self.top1 = top1
        self.top1conf = top1conf


def test_behavior_classifier_returns_none_on_missing_probs():
    result = FakeResult(probs=None)
    classifier = BehaviorClassifier(FakeModel([result]))
    prediction = classifier.classify_crop(crop="fake")
    assert prediction is None  # never fabricate a label


def test_behavior_classifier_parses_valid_top1():
    result = FakeResult(probs=FakeProbs(top1=3, top1conf=0.91), names={3: "Sleeping"})
    classifier = BehaviorClassifier(FakeModel([result]))
    prediction = classifier.classify_crop(crop="fake")
    assert prediction is not None
    assert prediction.label.value == "Sleeping"
    assert prediction.confidence == 0.91


def test_behavior_classifier_rejects_unrecognized_class_name():
    result = FakeResult(probs=FakeProbs(top1=0, top1conf=0.5), names={0: "NotARealClass"})
    classifier = BehaviorClassifier(FakeModel([result]))
    prediction = classifier.classify_crop(crop="fake")
    assert prediction is None
