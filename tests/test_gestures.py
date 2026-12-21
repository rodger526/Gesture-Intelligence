
import pytest

from app.vision.gestures import GestureInterpreter


def make_points():
    points = [
        {"x": 0.0, "y": 0.0, "z": 0.0}
        for _ in range(21)
    ]

    # Palm width = 1.0
    points[5] = {"x": 0.0, "y": 0.0, "z": 0.0}
    points[17] = {"x": 1.0, "y": 0.0, "z": 0.0}

    # Keep thumb and index tips separated by default.
    points[4] = {"x": 0.8, "y": 0.5, "z": 0.0}
    points[8] = {"x": 0.1, "y": 0.5, "z": 0.0}

    points[2] = {"x": 0.5, "y": 0.5, "z": 0.0}

    return points


@pytest.fixture
def interpreter():
    return GestureInterpreter()


@pytest.mark.parametrize(
    "states, expected",
    [
        ([True, True, True, True, True], "Palma abierta"),
        ([False, False, False, False, False], "Puño"),
        ([False, True, True, False, False], "Victoria"),
        ([False, True, False, False, True], "Rock"),
        ([False, True, False, False, False], "Índice"),
        ([True, False, False, False, False], "Pulgar extendido"),
        ([True, False, False, False, True], "Llamada"),
    ],
)
def test_basic_gesture_classification(interpreter, states, expected):
    points = make_points()

    _, detail = interpreter._classify(points, states)

    assert expected in detail or interpreter._classify(points, states)[0] == expected


def test_pinch_gesture(interpreter):
    points = make_points()
    points[4] = {"x": 0.10, "y": 0.5, "z": 0.0}
    points[8] = {"x": 0.12, "y": 0.5, "z": 0.0}

    gesture, _ = interpreter._classify(
        points,
        [False, False, False, False, False],
    )

    assert gesture == "Pinza"


def test_ok_gesture(interpreter):
    points = make_points()
    points[4] = {"x": 0.10, "y": 0.5, "z": 0.0}
    points[8] = {"x": 0.12, "y": 0.5, "z": 0.0}

    gesture, _ = interpreter._classify(
        points,
        [False, False, True, True, True],
    )

    assert gesture == "OK"



def test_stabilization_requires_temporal_majority(interpreter):
    # Dos observaciones de Puño establecen el primer gesto.
    interpreter._stabilize("Puño")
    result = interpreter._stabilize("Puño")

    assert result == "Puño"

    # Una observación diferente no debe cambiar el resultado.
    result = interpreter._stabilize("Victoria")

    assert result == "Puño"

    # La mayoría temporal cambia cuando Victoria aparece
    # tres veces dentro de la ventana de cinco observaciones.
    interpreter._stabilize("Victoria")
    result = interpreter._stabilize("Victoria")

    assert result == "Victoria"



def test_invalid_landmarks_are_rejected(interpreter):
    event, detail = interpreter.interpret([])

    assert event is None
    assert "21 landmarks" in detail


def test_reset_clears_gesture_history(interpreter):
    interpreter._stabilize("Puño")
    interpreter._stabilize("Puño")

    interpreter.reset()

    assert len(interpreter.history) == 0
    assert interpreter.current_gesture == "Esperando gesto"
    assert interpreter.confidence == 0.0
