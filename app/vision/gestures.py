
"""AURA Vision Core 2.0
Geometric hand-gesture recognition with temporal stabilization.
"""

from collections import Counter, deque
import math
import time


# MediaPipe hand landmark indices
WRIST = 0
THUMB_CMC = 1
THUMB_MCP = 2
THUMB_IP = 3
THUMB_TIP = 4

INDEX_MCP = 5
INDEX_PIP = 6
INDEX_TIP = 8

MIDDLE_MCP = 9
MIDDLE_PIP = 10
MIDDLE_TIP = 12

RING_MCP = 13
RING_PIP = 14
RING_TIP = 16

PINKY_MCP = 17
PINKY_PIP = 18
PINKY_TIP = 20

FINGER_DATA = (
    ("Índice", INDEX_MCP, INDEX_PIP, INDEX_TIP),
    ("Medio", MIDDLE_MCP, MIDDLE_PIP, MIDDLE_TIP),
    ("Anular", RING_MCP, RING_PIP, RING_TIP),
    ("Meñique", PINKY_MCP, PINKY_PIP, PINKY_TIP),
)


def distance(a, b):
    """Euclidean distance using normalized 3D landmarks."""
    return math.sqrt(
        (a["x"] - b["x"]) ** 2
        + (a["y"] - b["y"]) ** 2
        + (a["z"] - b["z"]) ** 2
    )


def angle(a, b, c):
    """Angle ABC in degrees."""
    ba = (
        a["x"] - b["x"],
        a["y"] - b["y"],
        a["z"] - b["z"],
    )
    bc = (
        c["x"] - b["x"],
        c["y"] - b["y"],
        c["z"] - b["z"],
    )

    dot = sum(x * y for x, y in zip(ba, bc))
    norm_ba = math.sqrt(sum(x * x for x in ba))
    norm_bc = math.sqrt(sum(x * x for x in bc))

    denominator = norm_ba * norm_bc
    if denominator < 1e-8:
        return 0.0

    cosine = max(-1.0, min(1.0, dot / denominator))
    return math.degrees(math.acos(cosine))


def fingers_up(points):
    """Compatibility helper: returns index, middle, ring and pinky states."""
    return [
        _finger_measure(points, mcp, pip, tip)[0]
        for _, mcp, pip, tip in FINGER_DATA
    ]


def _finger_measure(points, mcp_index, pip_index, tip_index):
    """Estimate finger extension from joint angle and relative length."""
    mcp = points[mcp_index]
    pip = points[pip_index]
    tip = points[tip_index]

    joint_angle = angle(mcp, pip, tip)
    palm_width = max(distance(points[INDEX_MCP], points[PINKY_MCP]), 1e-5)
    relative_length = distance(mcp, tip) / palm_width

    # Blend angle and extension length into a geometric score.
    angle_score = max(0.0, min(1.0, (joint_angle - 125.0) / 50.0))
    length_score = max(0.0, min(1.0, (relative_length - 0.45) / 0.75))
    score = 0.65 * angle_score + 0.35 * length_score

    return score >= 0.55, score, joint_angle, relative_length


def _thumb_measure(points):
    """Estimate thumb extension independently from the other fingers."""
    joint_angle = angle(
        points[THUMB_CMC],
        points[THUMB_MCP],
        points[THUMB_IP],
    )

    palm_width = max(distance(points[INDEX_MCP], points[PINKY_MCP]), 1e-5)
    spread = distance(points[THUMB_TIP], points[INDEX_MCP]) / palm_width

    angle_score = max(0.0, min(1.0, (joint_angle - 115.0) / 65.0))
    spread_score = max(0.0, min(1.0, (spread - 0.25) / 0.65))
    score = 0.55 * angle_score + 0.45 * spread_score

    return score >= 0.52, score, joint_angle, spread


class GestureInterpreter:
    """Geometric gesture classifier with temporal stabilization."""

    def __init__(self):
        self.history = deque(maxlen=5)
        self.last_emit = {}
        self.last_center = None
        self.last_center_time = 0.0

        self.last_gesture = "Esperando gesto"
        self.current_gesture = "Esperando gesto"
        self.confidence = 0.0
        self.finger_states = {}
        self.finger_scores = {}

    
    def reset(self):
        """Reset temporal state when a hand is no longer visible."""
        self.history.clear()
        self.last_center = None
        self.last_center_time = 0.0

        self.current_gesture = "Esperando gesto"
        self.last_gesture = "Esperando gesto"

        self.confidence = 0.0
        self.finger_states = {}
        self.finger_scores = {}

        self._last_stable_emitted = None
        self.last_emit.clear()


    def _emit(self, name, now, cooldown=0.65):
        self.last_gesture = name

        if now - self.last_emit.get(name, 0.0) < cooldown:
            return None

        self.last_emit[name] = now
        return name

    def _classify(self, points, states):
        thumb, index, middle, ring, pinky = states

        # Thumb-index pinch, with the other fingers distinguishing OK.
        palm_width = max(distance(points[INDEX_MCP], points[PINKY_MCP]), 1e-5)
        pinch_ratio = distance(points[THUMB_TIP], points[INDEX_TIP]) / palm_width

        if pinch_ratio < 0.28:
            if middle and ring and pinky:
                return "OK", "Pulgar e índice forman un círculo"
            return "Pinza", "Pulgar e índice están juntos"

        if all(states):
            return "Palma abierta", "Los cinco dedos están extendidos"

        if thumb and not any((index, middle, ring, pinky)):
            thumb_tip = points[THUMB_TIP]
            thumb_mcp = points[THUMB_MCP]
            vertical_delta = thumb_tip["y"] - thumb_mcp["y"]

            if vertical_delta < -0.10:
                return "Pulgar arriba", "Pulgar extendido hacia arriba"

            if vertical_delta > 0.10:
                return "Pulgar abajo", "Pulgar extendido hacia abajo"

            return "Pulgar extendido", "Pulgar separado de los demás dedos"

        if thumb and pinky and not index and not middle and not ring:
            return "Llamada", "Pulgar y meñique extendidos"

        if index and pinky and not middle and not ring:
            return "Rock", "Índice y meñique extendidos"

        if index and middle and not ring and not pinky:
            return "Victoria", "Índice y medio extendidos"

        if index and middle and ring and not pinky:
            return "Tres dedos", "Índice, medio y anular extendidos"

        if index and not middle and not ring and not pinky:
            return "Índice", "Índice extendido"

        if not any(states):
            return "Puño", "Todos los dedos están flexionados"

        if index and middle and ring and pinky:
            return "Palma abierta", "Cuatro dedos extendidos"

        return "Gesto no identificado", "Configuración de dedos no reconocida"

    def _stabilize(self, gesture):
        """Require a small temporal majority to avoid flickering."""
        self.history.append(gesture)

        counts = Counter(self.history)
        candidate, occurrences = counts.most_common(1)[0]

        if len(self.history) < 3 or occurrences >= 3:
            self.current_gesture = candidate

        return self.current_gesture

    def interpret(self, points):
        """Return (event, detail), preserving the original engine interface."""
        if len(points) != 21:
            self.reset()
            return None, "Se requieren exactamente 21 landmarks"

        now = time.monotonic()

        thumb_state, thumb_score, thumb_angle, thumb_spread = (
            _thumb_measure(points)
        )

        finger_results = [
            _finger_measure(points, mcp, pip, tip)
            for _, mcp, pip, tip in FINGER_DATA
        ]

        states = [thumb_state] + [result[0] for result in finger_results]
        scores = [thumb_score] + [result[1] for result in finger_results]

        self.finger_states = {
            "pulgar": states[0],
            "indice": states[1],
            "medio": states[2],
            "anular": states[3],
            "menique": states[4],
        }

        self.finger_scores = {
            "pulgar": round(scores[0], 3),
            "indice": round(scores[1], 3),
            "medio": round(scores[2], 3),
            "anular": round(scores[3], 3),
            "menique": round(scores[4], 3),
        }

        # Geometric confidence estimate, not a calibrated ML probability.
        margin = sum(abs(score - 0.5) * 2 for score in scores) / 5
        self.confidence = round(0.55 + 0.40 * margin, 3)

        raw_gesture, detail = self._classify(points, states)
        stable_gesture = self._stabilize(raw_gesture)

        # Hand center and movement tracking.
        center_point = points[9]
        center = (center_point["x"], center_point["y"])

        dx = 0.0
        dy = 0.0
        dt = 1.0

        if self.last_center is not None:
            dx = center[0] - self.last_center[0]
            dy = center[1] - self.last_center[1]
            dt = max(now - self.last_center_time, 0.001)

        self.last_center = center
        self.last_center_time = now

        event = None

        # Motion events are only emitted when the hand moves quickly.
        if dt < 0.28 and abs(dx) > 0.13:
            name = (
                "Deslizamiento derecha"
                if dx > 0
                else "Deslizamiento izquierda"
            )
            event = self._emit(name, now, 0.9)
            if event:
                return event, "Movimiento lateral detectado"

        if dt < 0.28 and abs(dy) > 0.13:
            name = (
                "Deslizamiento abajo"
                if dy > 0
                else "Deslizamiento arriba"
            )
            event = self._emit(name, now, 0.9)
            if event:
                return event, "Movimiento vertical detectado"

        self.last_gesture = stable_gesture

        # Emit only when the stabilized gesture changes.
        if stable_gesture != getattr(self, "_last_stable_emitted", None):
            event = self._emit(stable_gesture, now)
            self._last_stable_emitted = stable_gesture

        finger_count = sum(states)
        detail = (
            f"{detail} | {finger_count}/5 dedos | "
            f"Confianza: {self.confidence:.0%}"
        )

        return event, detail
