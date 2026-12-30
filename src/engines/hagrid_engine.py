"""HaGRIDv2 Dynamic Gestures ONNX engine (45 static gestures + 24 OC-SORT dynamic events)."""

from __future__ import annotations

import pathlib
import sys
import time

import cv2
import numpy as np
import onnxruntime as ort

from src.paths import get_base_dir

from .base import DynamicEvent, HandResult
from .labels import event_to_zh, gesture_to_zh

PROJECT_ROOT = get_base_dir()
UPSTREAM_DIR = PROJECT_ROOT / "third_party" / "dynamic_gestures"

if str(UPSTREAM_DIR) not in sys.path:
    sys.path.insert(0, str(UPSTREAM_DIR))

from ocsort import (  # noqa: E402
    KalmanBoxTracker,
    associate,
    ciou_batch,
    ct_dist,
    diou_batch,
    giou_batch,
    iou_batch,
    linear_assignment,
)
from utils.action_controller import Deque  # noqa: E402
from utils.enums import Event, targets as HAGRID_TARGETS  # noqa: E402
from utils.hand import Hand as UpstreamHand  # noqa: E402

_ASSO_FUNCS = {
    "iou": iou_batch,
    "giou": giou_batch,
    "ciou": ciou_batch,
    "diou": diou_batch,
    "ct_dist": ct_dist,
}

_MEAN = np.array([127.0, 127.0, 127.0], dtype=np.float32)
_STD = np.array([128.0, 128.0, 128.0], dtype=np.float32)


def _k_previous_obs(observations: dict, cur_age: int, k: int):
    if len(observations) == 0:
        return [-1, -1, -1, -1, -1]
    for i in range(k):
        dt = k - i
        if cur_age - dt in observations:
            return observations[cur_age - dt]
    max_age = max(observations.keys())
    return observations[max_age]


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.maximum(np.sum(exps, axis=1, keepdims=True), 1e-12)


def _preprocess_rgb(img_bgr: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, size).astype(np.float32)
    normalized = (resized - _MEAN) / _STD
    tensor = np.transpose(normalized, (2, 0, 1))
    return np.expand_dims(tensor, axis=0)


def _square_crop_box(box: np.ndarray, height: int, width: int) -> tuple[int, int, int, int]:
    x0, y0, x1, y1 = int(box[0]), int(box[1]), int(box[2]), int(box[3])
    w, h = x1 - x0, y1 - y0
    if h < w:
        y0 = max(0, y0 - int((w - h) / 2))
        y1 = min(height - 1, y0 + w)
    elif h > w:
        x0 = max(0, x0 - int((h - w) / 2))
        x1 = min(width - 1, x0 + h)
    x0 = max(0, min(width - 1, x0))
    y0 = max(0, min(height - 1, y0))
    x1 = max(0, min(width - 1, x1))
    y1 = max(0, min(height - 1, y1))
    return x0, y0, x1, y1


class HagridDynamicEngine:
    """Runs HaGRIDv2 hand detector + 45-class gesture classifier (ONNX) + OC-SORT tracking."""

    def __init__(
        self,
        detector_path: str | pathlib.Path,
        classifier_path: str | pathlib.Path,
        conf_threshold: float = 0.45,
        max_age: int = 30,
        min_hits: int = 2,
        iou_threshold: float = 0.3,
        maxlen: int = 30,
        min_frames: int = 20,
    ) -> None:
        self.detector_path = pathlib.Path(detector_path)
        self.classifier_path = pathlib.Path(classifier_path)
        if not self.detector_path.exists():
            raise FileNotFoundError(
                f"HaGRIDv2 detector ONNX not found: {self.detector_path}. Run download_models.py."
            )
        if not self.classifier_path.exists():
            raise FileNotFoundError(
                f"HaGRIDv2 classifier ONNX not found: {self.classifier_path}. Run download_models.py."
            )

        self.conf_threshold = conf_threshold
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self.maxlen = maxlen
        self.min_frames = min_frames
        self.delta_t = 3
        self.inertia = 0.2
        self.asso_func = _ASSO_FUNCS["giou"]

        # Create ONNX Runtime CPU sessions directly (avoiding upstream's empty provider_options bug)
        opts = ort.SessionOptions()
        opts.enable_mem_pattern = False
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

        self._det_sess = ort.InferenceSession(
            str(self.detector_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self._det_input = self._det_sess.get_inputs()[0].name
        self._det_outputs = [o.name for o in self._det_sess.get_outputs()]

        self._cls_sess = ort.InferenceSession(
            str(self.classifier_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self._cls_input = self._cls_sess.get_inputs()[0].name

        self.tracks: list[dict] = []
        self.frame_count = 0

    def reset(self) -> None:
        self.tracks.clear()
        self.frame_count = 0
        KalmanBoxTracker.count = 0

    def _detect_hands(self, frame_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        h, w = frame_bgr.shape[:2]
        inp = _preprocess_rgb(frame_bgr, (320, 240))
        boxes, _, probs = self._det_sess.run(self._det_outputs, {self._det_input: inp})

        if boxes is None or len(boxes) == 0:
            return np.empty((0, 4), dtype=np.int32), np.empty((0,), dtype=np.float32)

        boxes = np.asarray(boxes, dtype=np.float32).copy()
        probs = np.asarray(probs, dtype=np.float32).reshape(-1)

        boxes[:, 0] = np.clip(boxes[:, 0] * w, 0, w - 1)
        boxes[:, 1] = np.clip(boxes[:, 1] * h, 0, h - 1)
        boxes[:, 2] = np.clip(boxes[:, 2] * w, 0, w - 1)
        boxes[:, 3] = np.clip(boxes[:, 3] * h, 0, h - 1)

        valid = (
            (probs >= self.conf_threshold)
            & (boxes[:, 2] > boxes[:, 0] + 2)
            & (boxes[:, 3] > boxes[:, 1] + 2)
        )
        return boxes[valid].astype(np.int32), probs[valid]

    def _classify_crops(
        self,
        frame_bgr: np.ndarray,
        bboxes: np.ndarray,
    ) -> tuple[list[int], list[float]]:
        h, w = frame_bgr.shape[:2]
        crops: list[np.ndarray] = []
        for bbox in bboxes:
            x0, y0, x1, y1 = _square_crop_box(bbox, h, w)
            if x1 <= x0 + 1 or y1 <= y0 + 1:
                crop = np.zeros((128, 128, 3), dtype=np.uint8)
            else:
                crop = frame_bgr[y0:y1, x0:x1]
            crops.append(_preprocess_rgb(crop, (128, 128)))

        batch = np.concatenate(crops, axis=0).astype(np.float32)
        logits = np.asarray(self._cls_sess.run(None, {self._cls_input: batch})[0], dtype=np.float32)
        probs = _softmax(logits)
        label_ids = np.argmax(probs, axis=1).tolist()
        confs = probs[np.arange(len(label_ids)), label_ids].tolist()
        return label_ids, [float(c) for c in confs]

    def _update_tracks(
        self,
        dets: np.ndarray,
        label_ids: list[int],
        cls_confs: list[float],
    ) -> tuple[list[HandResult], list[DynamicEvent]]:
        if len(dets) == 0:
            for trk in self.tracks:
                trk["tracker"].update(None)
                trk["hands"].append(UpstreamHand(bbox=None, gesture=None))
            # Prune stale tracks and collect any pending events
            events = self._collect_events()
            self._prune_dead_tracks()
            return [], events

        self.frame_count += 1

        trks = np.zeros((len(self.tracks), 5), dtype=np.float32)
        to_del: list[int] = []
        for t in range(len(self.tracks)):
            pos = self.tracks[t]["tracker"].predict()[0]
            trks[t] = [pos[0], pos[1], pos[2], pos[3], 0]
            if np.any(np.isnan(pos)):
                to_del.append(t)
        trks = np.ma.compress_rows(np.ma.masked_invalid(trks))
        for t in reversed(to_del):
            self.tracks.pop(t)

        velocities = (
            np.array(
                [
                    trk["tracker"].velocity
                    if trk["tracker"].velocity is not None
                    else np.array((0, 0))
                    for trk in self.tracks
                ]
            )
            if self.tracks
            else np.empty((0, 2))
        )
        last_boxes = (
            np.array([trk["tracker"].last_observation for trk in self.tracks])
            if self.tracks
            else np.empty((0, 5))
        )
        k_observations = (
            np.array(
                [
                    _k_previous_obs(
                        trk["tracker"].observations,
                        trk["tracker"].age,
                        self.delta_t,
                    )
                    for trk in self.tracks
                ]
            )
            if self.tracks
            else np.empty((0, 5))
        )

        matched, unmatched_dets, unmatched_trks = associate(
            dets, trks, self.iou_threshold, velocities, k_observations, self.inertia
        )

        for det_idx, trk_idx in matched:
            trk = self.tracks[trk_idx]
            trk["tracker"].update(dets[det_idx, :])
            trk["hands"].append(
                UpstreamHand(bbox=dets[det_idx, :4], gesture=label_ids[det_idx])
            )
            trk["last_conf"] = cls_confs[det_idx]
            trk["last_det_conf"] = float(dets[det_idx, 4])

        # Second round OCR association
        if unmatched_dets.shape[0] > 0 and unmatched_trks.shape[0] > 0:
            left_dets = dets[unmatched_dets]
            left_trks = last_boxes[unmatched_trks]
            iou_left = np.array(self.asso_func(left_dets, left_trks))
            if iou_left.size > 0 and iou_left.max() > self.iou_threshold:
                rematched = linear_assignment(-iou_left)
                rm_det: list[int] = []
                rm_trk: list[int] = []
                for m in rematched:
                    det_ind, trk_ind = unmatched_dets[m[0]], unmatched_trks[m[1]]
                    if iou_left[m[0], m[1]] < self.iou_threshold:
                        continue
                    trk = self.tracks[trk_ind]
                    trk["tracker"].update(dets[det_ind, :])
                    trk["hands"].append(
                        UpstreamHand(bbox=dets[det_ind, :4], gesture=label_ids[det_ind])
                    )
                    trk["last_conf"] = cls_confs[det_ind]
                    trk["last_det_conf"] = float(dets[det_ind, 4])
                    rm_det.append(int(det_ind))
                    rm_trk.append(int(trk_ind))
                unmatched_dets = np.setdiff1d(unmatched_dets, np.array(rm_det, dtype=int))
                unmatched_trks = np.setdiff1d(unmatched_trks, np.array(rm_trk, dtype=int))

        for trk_idx in unmatched_trks:
            self.tracks[trk_idx]["tracker"].update(None)
            self.tracks[trk_idx]["hands"].append(UpstreamHand(bbox=None, gesture=None))

        for det_idx in unmatched_dets:
            hand_deque = Deque(self.maxlen, self.min_frames)
            hand_deque.append(
                UpstreamHand(bbox=dets[det_idx, :4], gesture=label_ids[det_idx])
            )
            self.tracks.append(
                {
                    "hands": hand_deque,
                    "tracker": KalmanBoxTracker(dets[det_idx, :], delta_t=self.delta_t),
                    "last_conf": cls_confs[det_idx],
                    "last_det_conf": float(dets[det_idx, 4]),
                    "last_emitted_action": None,
                }
            )

        events = self._collect_events()

        results: list[HandResult] = []
        for trk in reversed(self.tracks):
            if trk["tracker"].time_since_update < 1 and (
                trk["tracker"].hit_streak >= self.min_hits or self.frame_count <= self.min_hits
            ):
                if trk["tracker"].last_observation.sum() < 0:
                    box = trk["tracker"].get_state()[0]
                else:
                    box = trk["tracker"].last_observation[:4]
                track_id = int(trk["tracker"].id + 1)
                gesture_id = trk["hands"][-1].gesture if len(trk["hands"]) > 0 else None
                gesture_name = (
                    HAGRID_TARGETS[gesture_id]
                    if gesture_id is not None and 0 <= gesture_id < len(HAGRID_TARGETS)
                    else "unknown"
                )
                conf = float(trk.get("last_conf", 0.0))
                results.append(
                    HandResult(
                        hand_id=track_id,
                        source="hagrid",
                        bbox=(int(box[0]), int(box[1]), int(box[2]), int(box[3])),
                        static_gesture=gesture_name,
                        gesture_zh=gesture_to_zh(gesture_name),
                        confidence=conf,
                    )
                )

        self._prune_dead_tracks()
        results.sort(key=lambda h: h.hand_id)
        return results, events

    def _collect_events(self) -> list[DynamicEvent]:
        now = time.monotonic()
        events: list[DynamicEvent] = []
        for trk in self.tracks:
            action = trk["hands"].action
            if action is None or action == Event.UNKNOWN:
                trk["last_emitted_action"] = None
                continue
            # Avoid emitting DRAG continuously every frame while dragging
            if action in (Event.DRAG, Event.DRAG2, Event.DRAG3):
                if trk.get("last_emitted_action") != action:
                    events.append(
                        DynamicEvent(
                            track_id=int(trk["tracker"].id + 1),
                            event_name=action.name,
                            event_zh=event_to_zh(action.name),
                            timestamp=now,
                        )
                    )
                    trk["last_emitted_action"] = action
            else:
                events.append(
                    DynamicEvent(
                        track_id=int(trk["tracker"].id + 1),
                        event_name=action.name,
                        event_zh=event_to_zh(action.name),
                        timestamp=now,
                    )
                )
                trk["hands"].action = None
                trk["last_emitted_action"] = None
        return events

    def _prune_dead_tracks(self) -> None:
        self.tracks = [
            trk for trk in self.tracks if trk["tracker"].time_since_update <= self.max_age
        ]

    def predict(
        self,
        frame_bgr: np.ndarray,
        is_stream: bool = True,
    ) -> tuple[list[HandResult], list[DynamicEvent]]:
        if frame_bgr is None or frame_bgr.size == 0:
            return [], []

        bboxes, probs = self._detect_hands(frame_bgr)
        if len(bboxes) == 0:
            if is_stream:
                return self._update_tracks(np.empty((0, 5), dtype=np.float32), [], [])
            return [], []

        label_ids, cls_confs = self._classify_crops(frame_bgr, bboxes)

        if not is_stream:
            # Stateless single-image inference without tracker warmup delay
            results: list[HandResult] = []
            for idx, (box, lid, conf) in enumerate(zip(bboxes, label_ids, cls_confs)):
                gesture_name = (
                    HAGRID_TARGETS[lid] if 0 <= lid < len(HAGRID_TARGETS) else "unknown"
                )
                results.append(
                    HandResult(
                        hand_id=idx + 1,
                        source="hagrid",
                        bbox=(int(box[0]), int(box[1]), int(box[2]), int(box[3])),
                        static_gesture=gesture_name,
                        gesture_zh=gesture_to_zh(gesture_name),
                        confidence=conf,
                    )
                )
            return results, []

        dets = np.concatenate(
            (bboxes.astype(np.float32), np.expand_dims(probs.astype(np.float32), axis=1)),
            axis=1,
        )
        return self._update_tracks(dets, label_ids, cls_confs)
