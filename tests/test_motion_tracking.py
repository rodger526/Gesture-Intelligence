from app.vision.engine import VisionEngine


def create_test_engine():
    engine = VisionEngine.__new__(VisionEngine)
    engine.tracks = {}
    engine.next_track_id = 1
    return engine


def create_detection(x=0.5, y=0.5):
    return {
        "center": (x, y),
        "handedness": "Right",
        "handedness_confidence": 0.95,
    }


def test_each_hand_has_independent_motion_interpreter():
    engine = create_test_engine()

    first_id = engine._create_track(create_detection())
    second_id = engine._create_track(create_detection())

    first_motion = engine.tracks[first_id]["motion"]
    second_motion = engine.tracks[second_id]["motion"]

    assert first_motion is not second_motion

    # Movemos únicamente la primera mano.
    result = None

    for i in range(7):
        detected = first_motion.update(
            (0.2 + i * (0.28 / 6), 0.5),
            i * 0.05,
        )

        if detected is not None:
            result = detected
            break

    assert result == "Deslizamiento derecha"

    # El historial se limpia al detectar el movimiento.
    assert len(first_motion.history) == 0

    # La segunda mano no recibió ningún movimiento.
    assert len(second_motion.history) == 0

def test_expired_track_resets_motion_interpreter():
    engine = create_test_engine()

    track_id = engine._create_track(create_detection())
    track = engine.tracks[track_id]
    motion = track["motion"]

    motion.update((0.2, 0.5), 1.0)

    assert len(motion.history) == 1

    track["missed_frames"] = engine.MAX_MISSED_FRAMES

    engine._update_missing_tracks(set())

    assert track_id not in engine.tracks
    assert len(motion.history) == 0


def test_two_hands_keep_separate_motion_histories():
    engine = create_test_engine()

    first_id = engine._create_track(create_detection(0.2, 0.5))
    second_id = engine._create_track(create_detection(0.8, 0.5))

    first_motion = engine.tracks[first_id]["motion"]
    second_motion = engine.tracks[second_id]["motion"]

    first_motion.update((0.2, 0.5), 1.0)
    second_motion.update((0.8, 0.5), 1.0)

    first_motion.update((0.3, 0.5), 1.05)

    assert len(first_motion.history) == 2
    assert len(second_motion.history) == 1