
"""AURA Vision Engine — Persistent multi-hand tracking."""

import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

from app.vision.gestures import GestureInterpreter
from app.vision.motion import MotionInterpreter

class VisionEngine:
    MAX_HANDS = 2

    # Número de frames durante los que conservamos una mano perdida.
    MAX_MISSED_FRAMES = 8

    # Distancia máxima normalizada para asociar una detección a una pista.
    MAX_ASSOCIATION_DISTANCE = 0.35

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
            num_hands=self.MAX_HANDS,
            min_hand_detection_confidence=0.62,
            min_hand_presence_confidence=0.58,
            min_tracking_confidence=0.58,
        )

        self.hands = (
            mp.tasks.vision.HandLandmarker.create_from_options(options)
        )

        # Cada pista mantiene su propio intérprete y estado temporal.
        self.tracks = {}
        self.next_track_id = 1

        self.last_timestamp_ms = 0
        self.processed_frames = 0

    def _empty_result(self, gesture, detail):
        return {
            "detected": False,
            "gesture": gesture,
            "event": None,
            "detail": detail,
            "landmarks": [],
            "handedness": None,
            "handedness_confidence": 0.0,
            "confidence": 0.0,
            "fingers": {},
            "finger_scores": {},
            "hands": [],
            "hand_count": 0,
            "tracking": self._tracking_info(),
        }

    def _tracking_info(self):
        return {
            "active_tracks": sum(
                1 for track in self.tracks.values()
                if track["missed_frames"] == 0
            ),
            "temporarily_lost": sum(
                1 for track in self.tracks.values()
                if track["missed_frames"] > 0
            ),
            "retained_tracks": len(self.tracks),
        }

    @staticmethod
    def _serialize_landmarks(hand):
        return [
            {
                "x": round(point.x, 5),
                "y": round(point.y, 5),
                "z": round(point.z, 5),
            }
            for point in hand
        ]

    @staticmethod
    def _hand_center(points):
        """Calculate a stable palm center using five landmarks."""
        indices = (0, 5, 9, 13, 17)

        return (
            sum(points[i]["x"] for i in indices) / len(indices),
            sum(points[i]["y"] for i in indices) / len(indices),
        )

    @staticmethod
    def _association_cost(detection, track):
        """Compare a detection with an existing hand track."""
        dx = detection["center"][0] - track["center"][0]
        dy = detection["center"][1] - track["center"][1]

        distance = (dx * dx + dy * dy) ** 0.5

        # Use handedness as an additional identity signal.
        penalty = 0.0

        if (
            detection["handedness"] != "Desconocida"
            and track["handedness"] != "Desconocida"
            and detection["handedness"] != track["handedness"]
            and detection["handedness_confidence"] >= 0.75
            and track["handedness_confidence"] >= 0.75
        ):
            penalty = 0.12

        # A short disappearance slightly increases association cost.
        missed_penalty = track["missed_frames"] * 0.008

        return distance + penalty + missed_penalty

    def _create_track(self, detection):
        track_id = f"hand_{self.next_track_id}"
        self.next_track_id += 1

        self.tracks[track_id] = {
            "interpreter": GestureInterpreter(),
            "motion": MotionInterpreter(),
            "center": detection["center"],
            "handedness": detection["handedness"],
            "handedness_confidence": detection[
                "handedness_confidence"
            ],
            "missed_frames": 0,
        }

        return track_id

    def _update_missing_tracks(self, matched_track_ids):
        """Retain temporarily missing hands and expire old tracks."""
        expired = []

        for track_id, track in self.tracks.items():
            if track_id not in matched_track_ids:
                track["missed_frames"] += 1

                if track["missed_frames"] > self.MAX_MISSED_FRAMES:
                    track["interpreter"].reset()
                    track["motion"].reset()
                    expired.append(track_id)

        for track_id in expired:
            del self.tracks[track_id]

    def _assign_tracks(self, detections):
        """Associate detections with existing tracks."""
        candidates = []

        for detection_index, detection in enumerate(detections):
            for track_id, track in self.tracks.items():
                cost = self._association_cost(detection, track)

                if cost <= self.MAX_ASSOCIATION_DISTANCE:
                    candidates.append(
                        (cost, detection_index, track_id)
                    )

        # Greedy one-to-one matching. With a maximum of two hands,
        # this keeps the association logic small and predictable.
        candidates.sort(key=lambda item: item[0])

        assignments = {}
        matched_tracks = set()

        for _, detection_index, track_id in candidates:
            if detection_index in assignments:
                continue

            if track_id in matched_tracks:
                continue

            assignments[detection_index] = track_id
            matched_tracks.add(track_id)

        for detection_index, detection in enumerate(detections):
            if detection_index not in assignments:
                track_id = self._create_track(detection)
                assignments[detection_index] = track_id
                matched_tracks.add(track_id)

        return assignments, matched_tracks

    def process(self, frame_bytes: bytes):
        if not frame_bytes:
            return self._empty_result(
                "Sin imagen",
                "No se recibieron datos de imagen",
            )

        data = np.frombuffer(frame_bytes, dtype=np.uint8)
        frame = cv2.imdecode(data, cv2.IMREAD_COLOR)

        if frame is None:
            return self._empty_result(
                "Sin imagen",
                "No fue posible decodificar la imagen",
            )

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

        self.processed_frames += 1

        detections = []

        for index, hand_landmarks in enumerate(
            result.hand_landmarks or []
        ):
            points = self._serialize_landmarks(hand_landmarks)

            handedness = "Desconocida"
            handedness_confidence = 0.0

            if (
                result.handedness
                and index < len(result.handedness)
                and result.handedness[index]
            ):
                category = result.handedness[index][0]
                handedness = category.category_name
                handedness_confidence = round(
                    float(category.score),
                    3,
                )

            detections.append({
                "landmarks": points,
                "center": self._hand_center(points),
                "handedness": handedness,
                "handedness_confidence": handedness_confidence,
            })

        if not detections:
            self._update_missing_tracks(set())

            return self._empty_result(
                "Buscando mano...",
                "Coloca una o ambas manos frente a la cámara",
            )

        assignments, matched_tracks = self._assign_tracks(detections)

        detected_hands = []

        for index, detection in enumerate(detections):
            track_id = assignments[index]
            track = self.tracks[track_id]

            was_missing = track["missed_frames"] > 0

            # Update the identity and its temporal information.
            track["center"] = detection["center"]
            track["handedness"] = detection["handedness"]
            track["handedness_confidence"] = detection[
                "handedness_confidence"
            ]
            interpreter = track["interpreter"]
            motion = track["motion"]

            # Si recuperamos una mano después de desaparecer,
            # descartamos su historial anterior de movimiento.
            if was_missing:
                motion.reset()

            gesture_event, detail = interpreter.interpret(
                detection["landmarks"]
            )

            # El timestamp del motor de movimiento utiliza segundos.
            timestamp_seconds = timestamp_ms / 1000.0

            motion_event = motion.update(
                detection["center"],
                timestamp_seconds,
            )

            # Priorizamos el movimiento dinámico cuando se detecta.
            event = motion_event or gesture_event

            detected_hands.append({
                "id": track_id,
                "tracking_status": (
                    "reacquired" if was_missing else "tracked"
                ),
                "handedness": detection["handedness"],
                "handedness_confidence": detection[
                    "handedness_confidence"
                ],
                "gesture": interpreter.current_gesture,
                "event": event,
                "gesture_event": gesture_event,
                "motion_event": motion_event,
                "detail": detail,
                "landmarks": detection["landmarks"],
                "confidence": interpreter.confidence,
                "fingers": interpreter.finger_states,
                "finger_scores": interpreter.finger_scores,
            })

        self._update_missing_tracks(matched_tracks)

        # Backward compatibility with the original single-hand frontend.
        primary = detected_hands[0]

        return {
            "detected": True,
            "gesture": primary["gesture"],
            "event": primary["event"],
            "detail": primary["detail"],
            "landmarks": primary["landmarks"],
            "handedness": primary["handedness"],
            "handedness_confidence": primary[
                "handedness_confidence"
            ],
            "confidence": primary["confidence"],
            "fingers": primary["fingers"],
            "finger_scores": primary["finger_scores"],
            "hands": detected_hands,
            "hand_count": len(detected_hands),
            "tracking": self._tracking_info(),
        }

    def close(self):
        if self.hands is not None:
            self.hands.close()
            self.hands = None
