"""Shared data models for hand gesture analysis engines."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class FingerMetrics:
    """Geometric metrics for a single finger."""

    name: str
    angle_deg: float
    is_extended: bool


@dataclass
class HandResult:
    """Unified representation of a detected hand from any engine."""

    hand_id: int
    source: str  # "mediapipe" | "hagrid" | "fusion"
    bbox: tuple[int, int, int, int] | None = None  # (x1, y1, x2, y2)
    handedness: str | None = None  # "Left" | "Right"
    static_gesture: str = "unknown"
    gesture_zh: str = "未知"
    confidence: float = 0.0
    secondary_gesture: str | None = None
    secondary_confidence: float = 0.0
    landmarks_px: list[tuple[int, int]] | None = None
    landmarks_3d: list[tuple[float, float, float]] | None = None
    fingers: list[FingerMetrics] = field(default_factory=list)
    pinch_ratio: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "hand_id": self.hand_id,
            "source": self.source,
            "bbox": list(self.bbox) if self.bbox is not None else None,
            "handedness": self.handedness,
            "static_gesture": self.static_gesture,
            "gesture_zh": self.gesture_zh,
            "confidence": round(float(self.confidence), 4),
            "secondary_gesture": self.secondary_gesture,
            "secondary_confidence": round(float(self.secondary_confidence), 4),
            "landmarks_px": [[int(x), int(y)] for x, y in self.landmarks_px]
            if self.landmarks_px is not None
            else None,
            "landmarks_3d": [
                [round(float(x), 5), round(float(y), 5), round(float(z), 5)]
                for x, y, z in self.landmarks_3d
            ]
            if self.landmarks_3d is not None
            else None,
            "fingers": [asdict(f) for f in self.fingers],
            "pinch_ratio": round(float(self.pinch_ratio), 4)
            if self.pinch_ratio is not None
            else None,
        }


@dataclass
class DynamicEvent:
    """Dynamic interaction gesture triggered over a tracked hand sequence."""

    track_id: int
    event_name: str
    event_zh: str
    timestamp: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "track_id": int(self.track_id),
            "event_name": self.event_name,
            "event_zh": self.event_zh,
            "timestamp": round(float(self.timestamp), 3),
        }


@dataclass
class FrameAnalysisResult:
    """Complete analysis output for a single frame."""

    engine_mode: str
    hands: list[HandResult] = field(default_factory=list)
    dynamic_events: list[DynamicEvent] = field(default_factory=list)
    inference_ms: float = 0.0
    fps: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "engine_mode": self.engine_mode,
            "inference_ms": round(float(self.inference_ms), 2),
            "fps": round(float(self.fps), 2),
            "hand_count": len(self.hands),
            "hands": [h.to_dict() for h in self.hands],
            "dynamic_events": [e.to_dict() for e in self.dynamic_events],
        }
