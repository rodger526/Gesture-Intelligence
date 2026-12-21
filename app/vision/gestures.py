
"""Rule-based gesture recognition for AURA."""
from collections import deque
import math
import time

FINGER_TIPS = (8, 12, 16, 20)
FINGER_PIPS = (6, 10, 14, 18)


def distance(a, b):
    return math.hypot(
        a["x"] - b["x"],
        a["y"] - b["y"],
    )


def fingers_up(points):
    """Detect extended fingers using normalized landmark coordinates."""
    return [
        points[tip]["y"] < points[pip]["y"]
        for tip, pip in zip(FINGER_TIPS, FINGER_PIPS)
    ]


class GestureInterpreter:
    """Stateful gesture interpreter with cooldowns and motion detection."""

    def __init__(self):
        self.history = deque(maxlen=12)
        self.last_emit = {}
        self.last_center = None
        self.last_center_time = 0.0
        self.last_gesture = "Esperando gesto"

    def _emit(self, name, now, cooldown=0.65):
        # Always update the current gesture, even during cooldown.
        self.last_gesture = name

        if now - self.last_emit.get(name, 0) < cooldown:
            return None

        self.last_emit[name] = now
        return name

    def interpret(self, points):
        now = time.monotonic()

        up = fingers_up(points)
        count = sum(up)

        palm_center = points[9]
        thumb_index = distance(points[4], points[8])

        center = (palm_center["x"], palm_center["y"])

        dx = (
            0 if self.last_center is None
            else center[0] - self.last_center[0]
        )
        dy = (
            0 if self.last_center is None
            else center[1] - self.last_center[1]
        )

        dt = max(now - self.last_center_time, 0.001)

        self.last_center = center
        self.last_center_time = now

        # Pinch: thumb and index finger close together.
        if thumb_index < 0.045:
            event = self._emit("Pinza", now, 0.8)
            return event, "Pulgar e índice unidos"

        # Open palm: four or five extended fingers.
        # The thumb can be missed depending on hand orientation.
        if count >= 4:
            event = self._emit("Palma abierta", now, 0.8)
            return event, f"{count} dedos extendidos"

        # Victory: index and middle fingers extended.
        if count == 2 and up[1] and up[2]:
            event = self._emit("Victoria", now, 1.0)
            return event, "Índice y medio extendidos"

        # Index finger.
        if count == 1 and up[0]:
            event = self._emit("Índice", now, 0.8)
            return event, "Índice extendido"

        # Closed fist.
        if count == 0:
            event = self._emit("Puño", now, 0.8)
            return event, "Mano cerrada"

        # Motion gestures.
        if abs(dx) > 0.105 and dt < 0.28:
            name = (
                "Deslizamiento derecha"
                if dx > 0
                else "Deslizamiento izquierda"
            )
            event = self._emit(name, now, 0.9)

            if event:
                return event, "Movimiento lateral detectado"

        if abs(dy) > 0.11 and dt < 0.28:
            name = (
                "Deslizamiento abajo"
                if dy > 0
                else "Deslizamiento arriba"
            )
            event = self._emit(name, now, 0.9)

            if event:
                return event, "Movimiento vertical detectado"

        self.last_gesture = "Mano detectada"
        return None, f"{count} dedos extendidos"
