"""Google MediaPipe Tasks GestureRecognizer engine with 3D finger angle & pinch analytics."""

from __future__ import annotations

import pathlib
import time

import cv2
import mediapipe as mp
import numpy as np

from .base import FingerMetrics, HandResult
from .labels import gesture_to_zh

# (name, (joint_a, joint_b_vertex, joint_c)) for curl/bend angle computation
_FINGER_ANGLE_TRIPLETS: tuple[tuple[str, tuple[int, int, int]], ...] = (
    ("Thumb", (1, 2, 4)),
    ("Index", (5, 6, 8)),
    ("Middle", (9, 10, 12)),
    ("Ring", (13, 14, 16)),
    ("Pinky", (17, 18, 20)),
)

# Extension thresholds (degrees; straight finger ≈ 170-180°, bent < ~120°)
_EXTENDED_THRESHOLD_DEG: dict[str, float] = {
    "Thumb": 148.0,
    "Index": 152.0,
    "Middle": 152.0,
    "Ring": 150.0,
    "Pinky": 145.0,
}


def _angle_deg(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Compute interior angle ABC in degrees."""
    v1 = a - b
    v2 = c - b
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 < 1e-8 or n2 < 1e-8:
        return 0.0
    cos_theta = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
    return float(np.degrees(np.arccos(cos_theta)))


def compute_finger_metrics(
    landmarks_3d: list[tuple[float, float, float]],
) -> tuple[list[FingerMetrics], float]:
    """Compute per-finger bend angles, extension flags, and normalized thumb-index pinch ratio."""
    pts = np.asarray(landmarks_3d, dtype=np.float32)
    palm_width = float(np.linalg.norm(pts[5] - pts[17]))
    palm_height = float(np.linalg.norm(pts[0] - pts[9]))
    ref_scale = max(palm_width, palm_height * 0.85, 1e-6)

    fingers: list[FingerMetrics] = []
    for name, (ia, ib, ic) in _FINGER_ANGLE_TRIPLETS:
        angle = _angle_deg(pts[ia], pts[ib], pts[ic])
        if name == "Thumb":
            # Also check thumb tip distance from pinky MCP relative to palm width
            tip_dist = float(np.linalg.norm(pts[4] - pts[17])) / ref_scale
            is_ext = (angle >= _EXTENDED_THRESHOLD_DEG[name]) and (tip_dist > 1.05)
        else:
            # Tip further from wrist than PIP joint AND straight enough
            tip_to_wrist = float(np.linalg.norm(pts[ic] - pts[0]))
            pip_to_wrist = float(np.linalg.norm(pts[ib] - pts[0]))
            is_ext = (angle >= _EXTENDED_THRESHOLD_DEG[name]) and (tip_to_wrist > pip_to_wrist * 1.08)
        fingers.append(FingerMetrics(name=name, angle_deg=round(angle, 1), is_extended=is_ext))

    pinch_dist = float(np.linalg.norm(pts[4] - pts[8]))
    pinch_ratio = pinch_dist / ref_scale
    return fingers, round(pinch_ratio, 4)


def _geometric_fallback_gesture(fingers: list[FingerMetrics], pinch_ratio: float) -> str:
    if pinch_ratio < 0.28:
        return "Pinch"
    extended = sum(1 for f in fingers if f.is_extended)
    mapping = {
        0: "Fist",
        1: "One_Finger",
        2: "Two_Fingers",
        3: "Three_Fingers",
        4: "Four_Fingers",
        5: "Five_Fingers",
    }
    return mapping.get(extended, "None")


class MediaPipeGestureEngine:
    """Modern MediaPipe Tasks GestureRecognizer wrapper supporting IMAGE and VIDEO modes."""

    def __init__(
        self,
        model_path: str | pathlib.Path,
        num_hands: int = 2,
        min_hand_detection_confidence: float = 0.5,
        min_hand_presence_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ) -> None:
        self.model_path = pathlib.Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"MediaPipe model not found: {self.model_path}. Run download_models.py first."
            )

        self.num_hands = num_hands
        self.min_hand_detection_confidence = min_hand_detection_confidence
        self.min_hand_presence_confidence = min_hand_presence_confidence
        self.min_tracking_confidence = min_tracking_confidence

        self._image_recognizer = None
        self._video_recognizer = None
        self._last_timestamp_ms = -1

    def _create_recognizer(self, mode: mp.tasks.vision.RunningMode):
        base_options = mp.tasks.BaseOptions(model_asset_path=str(self.model_path))
        options = mp.tasks.vision.GestureRecognizerOptions(
            base_options=base_options,
            running_mode=mode,
            num_hands=self.num_hands,
            min_hand_detection_confidence=self.min_hand_detection_confidence,
            min_hand_presence_confidence=self.min_hand_presence_confidence,
            min_tracking_confidence=self.min_tracking_confidence,
        )
        return mp.tasks.vision.GestureRecognizer.create_from_options(options)

    def _get_recognizer(self, is_stream: bool):
        if is_stream:
            if self._video_recognizer is None:
                self._video_recognizer = self._create_recognizer(mp.tasks.vision.RunningMode.VIDEO)
            return self._video_recognizer
        if self._image_recognizer is None:
            self._image_recognizer = self._create_recognizer(mp.tasks.vision.RunningMode.IMAGE)
        return self._image_recognizer

    def reset(self) -> None:
        """Reset streaming recognizer state when switching videos or camera streams."""
        if self._video_recognizer is not None:
            try:
                self._video_recognizer.close()
            except Exception:
                pass
            self._video_recognizer = None
        self._last_timestamp_ms = -1

    def close(self) -> None:
        for attr in ("_image_recognizer", "_video_recognizer"):
            rec = getattr(self, attr)
            if rec is not None:
                try:
                    rec.close()
                except Exception:
                    pass
                setattr(self, attr, None)

    def predict(
        self,
        frame_bgr: np.ndarray,
        is_stream: bool = True,
        timestamp_ms: int | None = None,
    ) -> list[HandResult]:
        if frame_bgr is None or frame_bgr.size == 0:
            return []

        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        rgb = np.ascontiguousarray(rgb)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        recognizer = self._get_recognizer(is_stream)
        if is_stream:
            ts = int(time.monotonic() * 1000) if timestamp_ms is None else int(timestamp_ms)
            if ts <= self._last_timestamp_ms:
                ts = self._last_timestamp_ms + 1
            self._last_timestamp_ms = ts
            result = recognizer.recognize_for_video(mp_image, ts)
        else:
            result = recognizer.recognize(mp_image)

        hands: list[HandResult] = []
        if not result.hand_landmarks:
            return hands

        pad = max(8, int(min(w, h) * 0.025))
        for idx, lm_list in enumerate(result.hand_landmarks):
            pts_px = [
                (int(np.clip(lm.x * w, 0, w - 1)), int(np.clip(lm.y * h, 0, h - 1)))
                for lm in lm_list
            ]
            xs = [p[0] for p in pts_px]
            ys = [p[1] for p in pts_px]
            bbox = (
                max(0, min(xs) - pad),
                max(0, min(ys) - pad),
                min(w - 1, max(xs) + pad),
                min(h - 1, max(ys) + pad),
            )

            # Prefer metric 3D world landmarks for angle calculations; fall back to normalized.
            if result.hand_world_landmarks and idx < len(result.hand_world_landmarks):
                pts_3d = [(lm.x, lm.y, lm.z) for lm in result.hand_world_landmarks[idx]]
            else:
                pts_3d = [(lm.x, lm.y, lm.z) for lm in lm_list]

            fingers, pinch_ratio = compute_finger_metrics(pts_3d)

            handedness: str | None = None
            if result.handedness and idx < len(result.handedness) and result.handedness[idx]:
                handedness = result.handedness[idx][0].category_name

            gesture_name = "None"
            score = 0.0
            if result.gestures and idx < len(result.gestures) and result.gestures[idx]:
                top = result.gestures[idx][0]
                gesture_name = top.category_name or "None"
                score = float(top.score)

            if gesture_name == "None":
                fallback = _geometric_fallback_gesture(fingers, pinch_ratio)
                display_gesture = fallback
            else:
                display_gesture = gesture_name

            hands.append(
                HandResult(
                    hand_id=idx + 1,
                    source="mediapipe",
                    bbox=bbox,
                    handedness=handedness,
                    static_gesture=display_gesture,
                    gesture_zh=gesture_to_zh(display_gesture),
                    confidence=score,
                    secondary_gesture=gesture_name if gesture_name != display_gesture else None,
                    secondary_confidence=score if gesture_name != display_gesture else 0.0,
                    landmarks_px=pts_px,
                    landmarks_3d=pts_3d,
                    fingers=fingers,
                    pinch_ratio=pinch_ratio,
                )
            )
        return hands
