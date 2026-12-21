
from app.vision.engine import VisionEngine


def make_detection(x, y=0.5, handedness="Left"):
    return {
        "center": (x, y),
        "handedness": handedness,
        "handedness_confidence": 0.95,
        "landmarks": [],
    }


def make_engine():
    engine = VisionEngine.__new__(VisionEngine)
    engine.tracks = {}
    engine.next_track_id = 1
    return engine


def test_hand_keeps_same_id():
    engine = make_engine()

    first = [make_detection(0.25)]
    assignments, matched = engine._assign_tracks(first)
    first_id = assignments[0]

    engine._update_missing_tracks(matched)

    second = [make_detection(0.27)]
    assignments, matched = engine._assign_tracks(second)

    assert assignments[0] == first_id


def test_hand_recovers_after_temporary_loss():
    engine = make_engine()

    detections = [make_detection(0.25)]
    assignments, matched = engine._assign_tracks(detections)
    original_id = assignments[0]

    engine._update_missing_tracks(set())

    detections = [make_detection(0.26)]
    assignments, matched = engine._assign_tracks(detections)

    assert assignments[0] == original_id


def test_expired_track_is_removed():
    engine = make_engine()

    detections = [make_detection(0.25)]
    engine._assign_tracks(detections)

    for _ in range(engine.MAX_MISSED_FRAMES + 1):
        engine._update_missing_tracks(set())

    assert len(engine.tracks) == 0


def test_two_hands_have_different_ids():
    engine = make_engine()

    detections = [
        make_detection(0.20, handedness="Left"),
        make_detection(0.80, handedness="Right"),
    ]

    assignments, matched = engine._assign_tracks(detections)

    assert assignments[0] != assignments[1]
    assert len(set(assignments.values())) == 2


def test_two_detections_do_not_share_track():
    engine = make_engine()

    detections = [
        make_detection(0.20, handedness="Left"),
        make_detection(0.80, handedness="Right"),
    ]

    engine._assign_tracks(detections)

    assert len(engine.tracks) == 2
