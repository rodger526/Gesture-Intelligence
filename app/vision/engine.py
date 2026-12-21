
import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

from app.vision.gestures import GestureInterpreter


class VisionEngine:
    def __init__(self):
        model_path = (
            Path(__file__).resolve().parents[2]
            / "models"
            / "hand_landmarker.task"
        )

        if not model_path.exists():
            raise FileNotFoundError(
                f"No se encontró el modelo MediaPipe: {model_path}"
            )

        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(
                model_asset_path=str(model_path)
            ),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_hands=1,
            min_hand_detection_confidence=0.62,
            min_hand_presence_confidence=0.58,
            min_tracking_confidence=0.58,
        )

        self.hands = (
            mp.tasks.vision.HandLandmarker.create_from_options(options)
        )

        self.interpreter = GestureInterpreter()
        self.last_timestamp_ms = 0

    def process(self, frame_bytes: bytes):
        data = np.frombuffer(frame_bytes, dtype=np.uint8)
        frame = cv2.imdecode(data, cv2.IMREAD_COLOR)

        if frame is None:
            return {
                "detected": False,
                "gesture": "Sin imagen",
                "landmarks": [],
            }

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb,
        )

        timestamp_ms = time.monotonic_ns() // 1_000_000
        timestamp_ms = max(
            timestamp_ms,
            self.last_timestamp_ms + 1,
        )
        self.last_timestamp_ms = timestamp_ms

        result = self.hands.detect_for_video(
            mp_image,
            timestamp_ms,
        )

        if not result.hand_landmarks:
            return {
                "detected": False,
                "gesture": "Buscando mano...",
                "detail": "Coloca una mano frente a la cámara",
                "landmarks": [],
            }

        hand = result.hand_landmarks[0]

        points = [
            {
                "x": round(point.x, 5),
                "y": round(point.y, 5),
                "z": round(point.z, 5),
            }
            for point in hand
        ]

        gesture, detail = self.interpreter.interpret(points)

        handedness = "Mano"
        if result.handedness and result.handedness[0]:
            handedness = result.handedness[0][0].category_name

        return {
            "detected": True,
            "gesture": gesture or self.interpreter.last_gesture,
            "event": gesture,
            "detail": detail,
            "landmarks": points,
            "handedness": handedness,
        }

    def close(self):
        if self.hands:
            self.hands.close()
