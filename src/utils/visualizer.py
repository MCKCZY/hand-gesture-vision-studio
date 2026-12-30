"""OpenCV overlay renderer for hand boxes, 21-point skeletons, dynamic events, and HUD."""

from __future__ import annotations

import time
from collections import deque

import cv2
import numpy as np

from src.engines.base import DynamicEvent, FrameAnalysisResult

# Standard MediaPipe 21-landmark connections grouped by finger for color coding.
FINGER_CONNECTIONS: dict[str, tuple[tuple[int, int], ...]] = {
    "palm": ((0, 1), (0, 5), (5, 9), (9, 13), (13, 17), (0, 17)),
    "thumb": ((1, 2), (2, 3), (3, 4)),
    "index": ((5, 6), (6, 7), (7, 8)),
    "middle": ((9, 10), (10, 11), (11, 12)),
    "ring": ((13, 14), (14, 15), (15, 16)),
    "pinky": ((17, 18), (18, 19), (19, 20)),
}

# BGR colors
FINGER_COLORS: dict[str, tuple[int, int, int]] = {
    "palm": (210, 210, 210),
    "thumb": (64, 176, 255),
    "index": (80, 220, 120),
    "middle": (255, 200, 60),
    "ring": (220, 120, 255),
    "pinky": (110, 120, 255),
}

SOURCE_COLORS: dict[str, tuple[int, int, int]] = {
    "fusion": (80, 220, 160),
    "hagrid": (60, 180, 255),
    "mediapipe": (255, 175, 70),
}


class GestureVisualizer:
    """Renders structured FrameAnalysisResult annotations onto BGR frames."""

    def __init__(self, event_ttl_sec: float = 2.0) -> None:
        self.event_ttl_sec = event_ttl_sec
        self._recent_events: deque[DynamicEvent] = deque(maxlen=6)

    def reset(self) -> None:
        self._recent_events.clear()

    def draw(self, frame_bgr: np.ndarray, result: FrameAnalysisResult, show_hud: bool = True) -> np.ndarray:
        canvas = frame_bgr.copy()
        now = time.monotonic()

        for evt in result.dynamic_events:
            self._recent_events.append(evt)

        # Prune stale dynamic events for banner display
        while self._recent_events and (now - self._recent_events[0].timestamp) > self.event_ttl_sec:
            self._recent_events.popleft()

        for hand in result.hands:
            color = SOURCE_COLORS.get(hand.source, (0, 220, 180))

            # Draw bounding box & label banner
            if hand.bbox is not None:
                x1, y1, x2, y2 = hand.bbox
                cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)

                parts = [f"#{hand.hand_id}"]
                if hand.handedness:
                    parts.append(hand.handedness[0])
                parts.append(hand.static_gesture)
                if hand.confidence > 0:
                    parts.append(f"{hand.confidence * 100:.0f}%")
                label = " | ".join(parts)

                (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.56, 2)
                lx = max(0, min(x1, canvas.shape[1] - tw - 12))
                ly = max(th + baseline + 6, y1)
                cv2.rectangle(canvas, (lx, ly - th - baseline - 6), (lx + tw + 10, ly), color, -1)
                cv2.putText(
                    canvas,
                    label,
                    (lx + 5, ly - baseline - 2),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.56,
                    (15, 20, 25),
                    2,
                    cv2.LINE_AA,
                )

                # Secondary gesture tag (e.g., MediaPipe label in fusion mode)
                if hand.secondary_gesture and hand.secondary_gesture not in ("None", hand.static_gesture):
                    sec_label = f"MP: {hand.secondary_gesture} ({hand.secondary_confidence * 100:.0f}%)"
                    (stw, _), _ = cv2.getTextSize(sec_label, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 2)
                    sx = max(0, min(lx + 2, canvas.shape[1] - stw - 4))
                    sy = min(canvas.shape[0] - 8, y2 + 18)
                    cv2.putText(
                        canvas,
                        sec_label,
                        (sx, sy),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.48,
                        (245, 245, 245),
                        2,
                        cv2.LINE_AA,
                    )
                    cv2.putText(
                        canvas,
                        sec_label,
                        (sx, sy),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.48,
                        (255, 200, 90),
                        1,
                        cv2.LINE_AA,
                    )

            # Draw 21 hand landmarks & color-coded bones
            if hand.landmarks_px and len(hand.landmarks_px) == 21:
                pts = hand.landmarks_px
                for group, conns in FINGER_CONNECTIONS.items():
                    bone_color = FINGER_COLORS[group]
                    for a, b in conns:
                        cv2.line(canvas, pts[a], pts[b], bone_color, 2, cv2.LINE_AA)
                for idx, pt in enumerate(pts):
                    radius = 4 if idx in (0, 4, 8, 12, 16, 20) else 3
                    cv2.circle(canvas, pt, radius + 1, (20, 20, 20), -1, cv2.LINE_AA)
                    cv2.circle(canvas, pt, radius, (250, 250, 250), -1, cv2.LINE_AA)

        if show_hud:
            self._draw_hud(canvas, result)

        if self._recent_events:
            self._draw_event_banner(canvas, self._recent_events[-1])

        return canvas

    def _draw_hud(self, canvas: np.ndarray, result: FrameAnalysisResult) -> None:
        overlay = canvas.copy()
        panel_w = min(275, max(190, canvas.shape[1] - 16))
        cv2.rectangle(overlay, (10, 10), (10 + panel_w, 78), (18, 22, 28), -1)
        cv2.addWeighted(overlay, 0.72, canvas, 0.28, 0, canvas)
        cv2.rectangle(canvas, (10, 10), (10 + panel_w, 78), (80, 200, 160), 1, cv2.LINE_AA)

        cv2.putText(
            canvas,
            f"Engine: {result.engine_mode.upper()}",
            (18, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (90, 235, 175),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            f"FPS: {result.fps:.1f}  |  {result.inference_ms:.1f} ms",
            (18, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (235, 240, 245),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            f"Hands: {len(result.hands)}",
            (18, 69),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (190, 205, 220),
            1,
            cv2.LINE_AA,
        )

    def _draw_event_banner(self, canvas: np.ndarray, event: DynamicEvent) -> None:
        text = f"EVENT [#{event.track_id}]: {event.event_name}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.68, 2)
        h, w = canvas.shape[:2]
        x1 = max(10, (w - tw) // 2 - 14)
        y2 = h - 14
        y1 = max(10, y2 - th - 16)
        x2 = min(w - 10, x1 + tw + 28)

        overlay = canvas.copy()
        cv2.rectangle(overlay, (x1, y1), (x2, y2), (245, 130, 32), -1)
        cv2.addWeighted(overlay, 0.85, canvas, 0.15, 0, canvas)
        cv2.putText(
            canvas,
            text,
            (x1 + 14, y2 - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.68,
            (15, 18, 24),
            2,
            cv2.LINE_AA,
        )


def draw_analysis(frame_bgr: np.ndarray, result: FrameAnalysisResult, show_hud: bool = True) -> np.ndarray:
    """Stateless convenience helper for single-frame rendering."""
    return GestureVisualizer().draw(frame_bgr, result, show_hud=show_hud)
