
"""AURA Motion Engine — Dynamic hand movement recognition."""

from collections import deque
import math


class MotionInterpreter:
    """Detect directional hand movements from temporal coordinates."""

    WINDOW_SIZE = 12
    MIN_DURATION = 0.08
    MAX_DURATION = 0.55
    MIN_DISPLACEMENT = 0.18
    MIN_DIRECTIONALITY = 0.72
    COOLDOWN = 0.65

    def __init__(self):
        self.history = deque(maxlen=self.WINDOW_SIZE)
        self.last_emit = None

    def reset(self):
        self.history.clear()
        self.last_emit = None

    def update(self, center, timestamp):
        """
        Add a normalized hand center (x, y).

        Returns a movement event or None.
        """
        x, y = center

        if not all(math.isfinite(v) for v in (x, y, timestamp)):
            return None

        if self.history and timestamp <= self.history[-1][2]:
            return None

        self.history.append((x, y, timestamp))

        if len(self.history) < 4:
            return None

        first = self.history[0]
        last = self.history[-1]

        dx = last[0] - first[0]
        dy = last[1] - first[1]
        duration = last[2] - first[2]

        if not self.MIN_DURATION <= duration <= self.MAX_DURATION:
            return None

        displacement = math.hypot(dx, dy)

        if displacement < self.MIN_DISPLACEMENT:
            return None

        path_length = sum(
            math.hypot(
                self.history[i][0] - self.history[i - 1][0],
                self.history[i][1] - self.history[i - 1][1],
            )
            for i in range(1, len(self.history))
        )

        if path_length <= 1e-8:
            return None

        directionality = displacement / path_length

        if directionality < self.MIN_DIRECTIONALITY:
            return None

        if (
            self.last_emit is not None
            and timestamp - self.last_emit < self.COOLDOWN
        ):
            return None

        if abs(dx) >= abs(dy):
            event = (
                "Deslizamiento derecha"
                if dx > 0
                else "Deslizamiento izquierda"
            )
        else:
            event = (
                "Deslizamiento abajo"
                if dy > 0
                else "Deslizamiento arriba"
            )

        self.last_emit = timestamp
        self.history.clear()

        return event
