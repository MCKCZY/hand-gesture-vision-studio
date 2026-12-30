"""Unified dual-engine facade with IoU-based hand matching across HaGRIDv2 & MediaPipe."""

from __future__ import annotations

import pathlib
import time
from collections import deque

import numpy as np

from src.paths import get_base_dir

from .base import DynamicEvent, FrameAnalysisResult, HandResult
from .hagrid_engine import HagridDynamicEngine
from .mediapipe_engine import MediaPipeGestureEngine

VALID_MODES = ("fusion", "hagrid", "mediapipe")

PROJECT_ROOT = get_base_dir()
DEFAULT_MP_MODEL = PROJECT_ROOT / "models" / "gesture_recognizer.task"
DEFAULT_HAGRID_DIR = PROJECT_ROOT / "third_party" / "dynamic_gestures" / "models"


def _compute_iou(
    box_a: tuple[int, int, int, int] | None,
    box_b: tuple[int, int, int, int] | None,
) -> float:
    if box_a is None or box_b is None:
        return 0.0
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(1, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1, (bx2 - bx1) * (by2 - by1))
    return float(inter / (area_a + area_b - inter))


class GestureAnalysisPipeline:
    """Switchable hand gesture pipeline supporting fusion, hagrid, and mediapipe modes."""

    def __init__(
        self,
        mode: str = "fusion",
        mediapipe_model_path: str | pathlib.Path = DEFAULT_MP_MODEL,
        hagrid_detector_path: str | pathlib.Path = DEFAULT_HAGRID_DIR / "hand_detector.onnx",
        hagrid_classifier_path: str | pathlib.Path = DEFAULT_HAGRID_DIR / "crops_classifier.onnx",
        iou_match_threshold: float = 0.25,
    ) -> None:
        if mode not in VALID_MODES:
            raise ValueError(f"Unsupported mode '{mode}'. Choose one of {VALID_MODES}.")
        self.mode = mode
        self.iou_match_threshold = iou_match_threshold

        self.mediapipe_model_path = pathlib.Path(mediapipe_model_path)
        self.hagrid_detector_path = pathlib.Path(hagrid_detector_path)
        self.hagrid_classifier_path = pathlib.Path(hagrid_classifier_path)

        self._mp_engine: MediaPipeGestureEngine | None = None
        self._hagrid_engine: HagridDynamicEngine | None = None
        self._fps_window: deque[float] = deque(maxlen=20)
        self._last_frame_ts: float | None = None

        self._ensure_engines_for_mode()

    def _ensure_engines_for_mode(self) -> None:
        if self.mode in ("fusion", "mediapipe") and self._mp_engine is None:
            self._mp_engine = MediaPipeGestureEngine(self.mediapipe_model_path)
        if self.mode in ("fusion", "hagrid") and self._hagrid_engine is None:
            self._hagrid_engine = HagridDynamicEngine(
                self.hagrid_detector_path,
                self.hagrid_classifier_path,
            )

    def set_mode(self, mode: str) -> None:
        if mode not in VALID_MODES:
            raise ValueError(f"Unsupported mode '{mode}'. Choose one of {VALID_MODES}.")
        self.mode = mode
        self._ensure_engines_for_mode()

    def reset(self) -> None:
        if self._mp_engine is not None:
            self._mp_engine.reset()
        if self._hagrid_engine is not None:
            self._hagrid_engine.reset()
        self._fps_window.clear()
        self._last_frame_ts = None

    def close(self) -> None:
        if self._mp_engine is not None:
            self._mp_engine.close()
            self._mp_engine = None
        self._hagrid_engine = None

    def _update_fps(self, inference_ms: float) -> float:
        now = time.perf_counter()
        if self._last_frame_ts is not None:
            dt = now - self._last_frame_ts
            if dt > 1e-6:
                self._fps_window.append(1.0 / dt)
        self._last_frame_ts = now
        if self._fps_window:
            return float(sum(self._fps_window) / len(self._fps_window))
        return 1000.0 / max(inference_ms, 1.0)

    def _merge_hands(
        self,
        hagrid_hands: list[HandResult],
        mp_hands: list[HandResult],
    ) -> list[HandResult]:
        if not hagrid_hands:
            return mp_hands
        if not mp_hands:
            return hagrid_hands

        # Greedy IoU matching between HaGRIDv2 tracks and MediaPipe detections
        pairs: list[tuple[float, int, int]] = []
        for hi, hh in enumerate(hagrid_hands):
            for mi, mh in enumerate(mp_hands):
                iou = _compute_iou(hh.bbox, mh.bbox)
                if iou >= self.iou_match_threshold:
                    pairs.append((iou, hi, mi))
        pairs.sort(key=lambda x: x[0], reverse=True)

        matched_h: set[int] = set()
        matched_m: set[int] = set()
        merged: list[HandResult] = []

        for _, hi, mi in pairs:
            if hi in matched_h or mi in matched_m:
                continue
            matched_h.add(hi)
            matched_m.add(mi)
            hh = hagrid_hands[hi]
            mh = mp_hands[mi]
            merged.append(
                HandResult(
                    hand_id=hh.hand_id,
                    source="fusion",
                    bbox=hh.bbox or mh.bbox,
                    handedness=mh.handedness,
                    static_gesture=hh.static_gesture,
                    gesture_zh=hh.gesture_zh,
                    confidence=hh.confidence,
                    secondary_gesture=mh.static_gesture,
                    secondary_confidence=mh.confidence,
                    landmarks_px=mh.landmarks_px,
                    landmarks_3d=mh.landmarks_3d,
                    fingers=mh.fingers,
                    pinch_ratio=mh.pinch_ratio,
                )
            )

        for hi, hh in enumerate(hagrid_hands):
            if hi not in matched_h:
                merged.append(hh)

        next_id = max((h.hand_id for h in merged), default=0) + 1
        for mi, mh in enumerate(mp_hands):
            if mi not in matched_m:
                mh.hand_id = next_id
                next_id += 1
                merged.append(mh)

        return merged

    def analyze_frame(
        self,
        frame_bgr: np.ndarray,
        is_stream: bool = True,
        timestamp_ms: int | None = None,
    ) -> FrameAnalysisResult:
        t0 = time.perf_counter()
        hands: list[HandResult] = []
        dynamic_events: list[DynamicEvent] = []

        if self.mode == "hagrid":
            assert self._hagrid_engine is not None
            hands, dynamic_events = self._hagrid_engine.predict(frame_bgr, is_stream=is_stream)
        elif self.mode == "mediapipe":
            assert self._mp_engine is not None
            hands = self._mp_engine.predict(
                frame_bgr,
                is_stream=is_stream,
                timestamp_ms=timestamp_ms,
            )
        else:  # fusion
            assert self._hagrid_engine is not None and self._mp_engine is not None
            h_hands, dynamic_events = self._hagrid_engine.predict(frame_bgr, is_stream=is_stream)
            m_hands = self._mp_engine.predict(
                frame_bgr,
                is_stream=is_stream,
                timestamp_ms=timestamp_ms,
            )
            hands = self._merge_hands(h_hands, m_hands)

        inference_ms = (time.perf_counter() - t0) * 1000.0
        fps = self._update_fps(inference_ms)
        return FrameAnalysisResult(
            engine_mode=self.mode,
            hands=hands,
            dynamic_events=dynamic_events,
            inference_ms=inference_ms,
            fps=fps,
        )
