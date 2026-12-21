
import pytest

from app.vision.motion import MotionInterpreter


@pytest.mark.parametrize(
    "start,end,expected",
    [
        ((0.20, 0.50), (0.48, 0.50), "Deslizamiento derecha"),
        ((0.70, 0.50), (0.42, 0.50), "Deslizamiento izquierda"),
        ((0.50, 0.70), (0.50, 0.42), "Deslizamiento arriba"),
        ((0.50, 0.20), (0.50, 0.48), "Deslizamiento abajo"),
    ],
)
def test_directional_movements(start, end, expected):
    motion = MotionInterpreter()

    result = None

    for i in range(7):
        ratio = i / 6
        center = (
            start[0] + (end[0] - start[0]) * ratio,
            start[1] + (end[1] - start[1]) * ratio,
        )

        detected = motion.update(center, i * 0.05)

        if detected is not None:
            result = detected

    assert result == expected

def test_small_movement_is_ignored():
    motion = MotionInterpreter()

    result = None

    for i in range(7):
        result = motion.update(
            (0.40 + i * 0.005, 0.50),
            i * 0.05,
        )

    assert result is None


def test_non_monotonic_timestamp_is_ignored():
    motion = MotionInterpreter()

    motion.update((0.2, 0.5), 1.0)
    result = motion.update((0.3, 0.5), 0.9)

    assert result is None


def test_reset_clears_motion_history():
    motion = MotionInterpreter()

    motion.update((0.2, 0.5), 0.0)
    motion.update((0.3, 0.5), 0.05)

    motion.reset()

    assert len(motion.history) == 0
