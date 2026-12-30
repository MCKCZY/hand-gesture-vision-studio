"""Command-line demo for dual-engine hand gesture analysis (camera / video / gif / image)."""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

import cv2
import numpy as np

from src.engines import GestureAnalysisPipeline
from src.utils import GestureVisualizer

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Hand Gesture Vision Analysis CLI (HaGRIDv2 ONNX + MediaPipe Tasks)"
    )
    parser.add_argument(
        "--source",
        default="0",
        help="Camera index (e.g. 0), image path, video path, or animated GIF path.",
    )
    parser.add_argument(
        "--engine",
        default="fusion",
        choices=("fusion", "hagrid", "mediapipe"),
        help="Select inference engine mode.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional output image or video path.",
    )
    parser.add_argument(
        "--save-json",
        default=None,
        help="Optional path to export frame analysis results as JSON.",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Disable OpenCV preview window (for batch / automated runs).",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Optional maximum number of frames to process for video/camera sources.",
    )
    parser.add_argument(
        "--flip",
        action="store_true",
        help="Mirror input horizontally (useful for front-facing webcams).",
    )
    return parser.parse_args()


def _save_json(path_str: str, payload: dict) -> None:
    out = pathlib.Path(path_str)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[OK] Saved JSON report: {out}")


def _run_image(args: argparse.Namespace, pipeline: GestureAnalysisPipeline, visualizer: GestureVisualizer) -> int:
    img = cv2.imread(args.source)
    if img is None:
        print(f"[ERR] Failed to read image: {args.source}", file=sys.stderr)
        return 1
    if args.flip:
        img = cv2.flip(img, 1)

    result = pipeline.analyze_frame(img, is_stream=False)
    annotated = visualizer.draw(img, result)

    print(
        f"[IMAGE] engine={result.engine_mode} hands={len(result.hands)} "
        f"latency={result.inference_ms:.1f}ms"
    )
    for h in result.hands:
        print(
            f"  - Hand #{h.hand_id} ({h.source}, {h.handedness or '?'}): "
            f"{h.static_gesture} [{h.gesture_zh}] conf={h.confidence:.2f} pinch={h.pinch_ratio}"
        )

    if args.output:
        out_path = pathlib.Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_path), annotated)
        print(f"[OK] Saved annotated image: {out_path}")

    if args.save_json:
        _save_json(
            args.save_json,
            {
                "source": args.source,
                "source_type": "image",
                "engine": args.engine,
                "result": result.to_dict(),
            },
        )

    if not args.headless:
        cv2.imshow("Hand Gesture Vision CLI", annotated)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    return 0


def _run_stream(args: argparse.Namespace, pipeline: GestureAnalysisPipeline, visualizer: GestureVisualizer) -> int:
    src: int | str = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        print(f"[ERR] Failed to open video/camera source: {args.source}", file=sys.stderr)
        return 1

    fps_in = cap.get(cv2.CAP_PROP_FPS)
    if not fps_in or np.isnan(fps_in) or fps_in <= 1.0:
        fps_in = 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480

    writer = None
    save_image_on_exit = False
    if args.output:
        out_path = pathlib.Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if out_path.suffix.lower() in IMAGE_EXTS:
            save_image_on_exit = True
        else:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(out_path), fourcc, min(fps_in, 60.0), (width, height))

    frames_log: list[dict] = []
    all_events: list[dict] = []
    best_annotated = None
    best_hand_count = -1
    latencies: list[float] = []
    frame_idx = 0

    try:
        while True:
            if args.max_frames is not None and frame_idx >= args.max_frames:
                break
            ret, frame = cap.read()
            if not ret or frame is None:
                break
            if args.flip:
                frame = cv2.flip(frame, 1)

            ts_ms = int(round((frame_idx / fps_in) * 1000.0))
            result = pipeline.analyze_frame(frame, is_stream=True, timestamp_ms=ts_ms)
            annotated = visualizer.draw(frame, result)
            latencies.append(result.inference_ms)

            if writer is not None:
                if annotated.shape[1] != width or annotated.shape[0] != height:
                    annotated_w = cv2.resize(annotated, (width, height))
                else:
                    annotated_w = annotated
                writer.write(annotated_w)

            if save_image_on_exit and len(result.hands) > best_hand_count:
                best_hand_count = len(result.hands)
                best_annotated = annotated.copy()

            if args.save_json:
                entry = result.to_dict()
                entry["frame_index"] = frame_idx
                frames_log.append(entry)

            for evt in result.dynamic_events:
                print(
                    f"[EVENT] frame={frame_idx} track=#{evt.track_id} "
                    f"{evt.event_name} ({evt.event_zh})"
                )
                all_events.append({"frame_index": frame_idx, **evt.to_dict()})

            if not args.headless:
                cv2.imshow("Hand Gesture Vision CLI", annotated)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                elif key == ord("1"):
                    pipeline.set_mode("fusion")
                elif key == ord("2"):
                    pipeline.set_mode("hagrid")
                elif key == ord("3"):
                    pipeline.set_mode("mediapipe")

            frame_idx += 1
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if not args.headless:
            cv2.destroyAllWindows()

    if save_image_on_exit and best_annotated is not None and args.output:
        cv2.imwrite(args.output, best_annotated)
        print(f"[OK] Saved best annotated frame: {args.output}")
    elif writer is not None and args.output:
        print(f"[OK] Saved annotated video: {args.output}")

    avg_ms = float(np.mean(latencies)) if latencies else 0.0
    avg_fps = (1000.0 / avg_ms) if avg_ms > 0 else 0.0
    detected_frames = sum(1 for f in frames_log if f["hand_count"] > 0) if frames_log else None
    summary = (
        f"[STREAM] engine={args.engine} frames={frame_idx} "
        f"avg_latency={avg_ms:.1f}ms est_cpu_fps={avg_fps:.1f} events={len(all_events)}"
    )
    if detected_frames is not None:
        summary += f" detected_frames={detected_frames}/{frame_idx}"
    print(summary)

    if args.save_json:
        _save_json(
            args.save_json,
            {
                "source": args.source,
                "source_type": "stream",
                "engine": args.engine,
                "total_frames": frame_idx,
                "avg_latency_ms": round(avg_ms, 2),
                "estimated_fps": round(avg_fps, 2),
                "events_count": len(all_events),
                "events": all_events,
                "frames": frames_log,
            },
        )
    return 0


def main() -> int:
    args = parse_args()
    pipeline = GestureAnalysisPipeline(mode=args.engine)
    visualizer = GestureVisualizer()
    try:
        src_path = pathlib.Path(args.source)
        if not args.source.isdigit() and src_path.suffix.lower() in IMAGE_EXTS:
            return _run_image(args, pipeline, visualizer)
        return _run_stream(args, pipeline, visualizer)
    finally:
        pipeline.close()


if __name__ == "__main__":
    sys.exit(main())
