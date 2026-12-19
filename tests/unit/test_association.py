from backend.inference.association import associate_objects_to_persons
from backend.inference.object_detection import ObjectDetection
from backend.inference.schemas import BoundingBox


def make_obj(cls, cx, cy):
    return ObjectDetection(
        object_class=cls, confidence=0.9,
        bbox=BoundingBox(x1=cx - 5, y1=cy - 5, x2=cx + 5, y2=cy + 5),
    )


def make_person_bbox(cx, cy):
    return BoundingBox(x1=cx - 50, y1=cy - 50, x2=cx + 50, y2=cy + 50)


def test_object_associates_to_nearest_person():
    persons = {"t1": make_person_bbox(100, 100), "t2": make_person_bbox(500, 500)}
    obj = make_obj("mobile_phone", 110, 110)
    result = associate_objects_to_persons([obj], persons, max_distance_px=250)
    assert len(result["t1"]) == 1
    assert len(result["t2"]) == 0


def test_object_beyond_max_distance_is_dropped_not_forced():
    persons = {"t1": make_person_bbox(0, 0)}
    obj = make_obj("mobile_phone", 1000, 1000)
    result = associate_objects_to_persons([obj], persons, max_distance_px=250)
    assert result["t1"] == []  # never falsely attributed


def test_no_persons_returns_empty_mapping():
    obj = make_obj("book", 0, 0)
    result = associate_objects_to_persons([obj], {}, max_distance_px=250)
    assert result == {}


def test_object_contained_in_large_bbox_is_associated():
    # Large person bbox (e.g. 500x800 px) in 1080p video
    # Person center is at (350, 500)
    person = BoundingBox(x1=100, y1=100, x2=600, y2=900)
    # Phone held at bottom right inside bbox: (580, 880)
    # Centroid distance is hypot(580-350, 880-500) = hypot(230, 380) = 444px (> 250px)
    obj = make_obj("mobile_phone", 580, 880)
    result = associate_objects_to_persons([obj], {"t1": person}, max_distance_px=250)
    assert len(result["t1"]) == 1
    assert result["t1"][0].object_class == "mobile_phone"


def test_object_near_person_boundary_is_associated():
    # Person bbox from x1=100, y1=100, x2=300, y2=400 (center 200, 250)
    person = BoundingBox(x1=100, y1=100, x2=300, y2=400)
    # Phone on desk right in front: (200, 430) -> 30px from boundary
    obj = make_obj("mobile_phone", 200, 430)
    result = associate_objects_to_persons([obj], {"t1": person}, max_distance_px=250)
    assert len(result["t1"]) == 1

