"""PyQt6 dark-themed desktop studio for dual-engine real-time hand gesture vision analysis."""

from __future__ import annotations

import datetime
import json
import pathlib
import sys

import cv2
import numpy as np
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from src.engines import FrameAnalysisResult, GestureAnalysisPipeline
from src.utils import GestureVisualizer

DARK_STYLESHEET = """
QMainWindow, QWidget {
    background-color: #10151c;
    color: #e6edf3;
    font-family: "Noto Sans CJK SC", "Microsoft YaHei", "Inter", "Segoe UI", sans-serif;
    font-size: 13px;
}
QGroupBox {
    background-color: #161d27;
    border: 1px solid #263242;
    border-radius: 10px;
    margin-top: 12px;
    padding: 12px 10px 10px 10px;
    font-weight: 600;
    color: #7ee2b8;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 12px;
    padding: 0 6px;
}
QPushButton {
    background-color: #212c3b;
    border: 1px solid #324256;
    border-radius: 7px;
    padding: 7px 12px;
    color: #e6edf3;
    font-weight: 500;
}
QPushButton:hover {
    background-color: #2c3b4f;
    border-color: #4db894;
}
QPushButton:pressed {
    background-color: #1b2430;
}
QPushButton#primaryBtn {
    background-color: #1f7a5c;
    border-color: #2ea57d;
    color: #ffffff;
    font-weight: 600;
}
QPushButton#primaryBtn:hover {
    background-color: #279470;
}
QPushButton#dangerBtn {
    background-color: #8c2d3b;
    border-color: #b24152;
}
QComboBox {
    background-color: #1c2531;
    border: 1px solid #324256;
    border-radius: 6px;
    padding: 6px 10px;
    color: #e6edf3;
}
QProgressBar {
    background-color: #1f2835;
    border: 1px solid #2f3e52;
    border-radius: 5px;
    text-align: center;
    height: 16px;
    font-size: 11px;
    color: #dce6f0;
}
QProgressBar::chunk {
    background-color: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #239b74, stop:1 #4fd1a5);
    border-radius: 4px;
}
QListWidget {
    background-color: #111720;
    border: 1px solid #263242;
    border-radius: 6px;
    padding: 4px;
}
QLabel#canvasLabel {
    background-color: #0b0f14;
    border: 1px solid #263242;
    border-radius: 10px;
    color: #7d8da1;
}
QLabel#metricValue {
    font-size: 19px;
    font-weight: 700;
    color: #ffffff;
}
QLabel#metricCaption {
    font-size: 11px;
    color: #8fa2b7;
}
QLabel#gestureBadge {
    font-size: 16px;
    font-weight: 700;
    color: #5ee6b5;
    background-color: #10261f;
    border: 1px solid #1f6c52;
    border-radius: 8px;
    padding: 8px;
}
"""

ENGINE_OPTIONS = [
    ("双引擎融合 (Fusion: HaGRIDv2 + MediaPipe)", "fusion"),
    ("HaGRIDv2 动态手势 (ONNX 45静态+24动态)", "hagrid"),
    ("MediaPipe 21点 3D 骨架与角度分析", "mediapipe"),
]

FINGER_ZH = {
    "Thumb": "拇指",
    "Index": "食指",
    "Middle": "中指",
    "Ring": "无名指",
    "Pinky": "小指",
}


class HandGestureStudio(QMainWindow):
    """Desktop GUI supporting live webcam, image, and video/GIF gesture analysis."""

    def __init__(self, initial_engine: str = "fusion") -> None:
        super().__init__()
        self.setWindowTitle("Hand Gesture Vision Studio — 双引擎实时手势分析")
        self.resize(1320, 820)
        self.setStyleSheet(DARK_STYLESHEET)

        self.pipeline = GestureAnalysisPipeline(mode=initial_engine)
        self.visualizer = GestureVisualizer(event_ttl_sec=2.0)

        self._cap: cv2.VideoCapture | None = None
        self._is_camera = False
        self._stream_fps = 30.0
        self._frame_idx = 0
        self._static_frame_bgr: np.ndarray | None = None
        self._last_annotated_bgr: np.ndarray | None = None
        self._last_result: FrameAnalysisResult | None = None

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._on_timer_tick)

        self._build_ui(initial_engine)

    def _build_ui(self, initial_engine: str) -> None:
        root = QWidget()
        self.setCentralWidget(root)
        main_layout = QHBoxLayout(root)
        main_layout.setContentsMargins(12, 12, 12, 12)
        main_layout.setSpacing(12)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        main_layout.addWidget(splitter)

        # Left video / image canvas
        canvas_container = QWidget()
        canvas_layout = QVBoxLayout(canvas_container)
        canvas_layout.setContentsMargins(0, 0, 0, 0)

        self.canvas_label = QLabel(
            "点击右侧「开启摄像头」「打开图片」或「打开视频/GIF」开始手势分析"
        )
        self.canvas_label.setObjectName("canvasLabel")
        self.canvas_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.canvas_label.setMinimumSize(640, 480)
        canvas_layout.addWidget(self.canvas_label, 1)

        self.status_bar_label = QLabel("就绪 | 引擎: FUSION | 后端: CPU (ONNX Runtime + MediaPipe Tasks)")
        self.status_bar_label.setStyleSheet("color: #8fa2b7; padding: 4px 6px;")
        canvas_layout.addWidget(self.status_bar_label)

        splitter.addWidget(canvas_container)

        # Right scrollable control & telemetry panel
        right_scroll = QScrollArea()
        right_scroll.setWidgetResizable(True)
        right_scroll.setMinimumWidth(360)
        right_scroll.setMaximumWidth(460)
        right_scroll.setFrameShape(QScrollArea.Shape.NoFrame)

        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(4, 0, 4, 0)
        right_layout.setSpacing(8)

        # 1. Source Controls
        src_group = QGroupBox("输入源控制")
        src_grid = QGridLayout(src_group)
        src_grid.setSpacing(8)

        self.cam_combo = QComboBox()
        for i in range(4):
            self.cam_combo.addItem(f"摄像头 #{i}", i)
        src_grid.addWidget(QLabel("设备:"), 0, 0)
        src_grid.addWidget(self.cam_combo, 0, 1)

        self.flip_check = QCheckBox("镜像翻转")
        self.flip_check.setChecked(True)
        src_grid.addWidget(self.flip_check, 0, 2)

        self.cam_btn = QPushButton("开启摄像头")
        self.cam_btn.setObjectName("primaryBtn")
        self.cam_btn.clicked.connect(self._toggle_camera)
        src_grid.addWidget(self.cam_btn, 1, 0, 1, 3)

        self.open_img_btn = QPushButton("打开图片")
        self.open_img_btn.clicked.connect(self.open_image_dialog)
        src_grid.addWidget(self.open_img_btn, 2, 0)

        self.open_vid_btn = QPushButton("打开视频/GIF")
        self.open_vid_btn.clicked.connect(self.open_video_dialog)
        src_grid.addWidget(self.open_vid_btn, 2, 1, 1, 2)

        self.save_img_btn = QPushButton("保存截图")
        self.save_img_btn.clicked.connect(self._save_snapshot)
        src_grid.addWidget(self.save_img_btn, 3, 0)

        self.export_json_btn = QPushButton("导出 JSON")
        self.export_json_btn.clicked.connect(self._export_json)
        src_grid.addWidget(self.export_json_btn, 3, 1, 1, 2)

        right_layout.addWidget(src_group)

        # 2. Engine Selector
        eng_group = QGroupBox("视觉模型引擎")
        eng_layout = QVBoxLayout(eng_group)
        self.engine_combo = QComboBox()
        selected_idx = 0
        for idx, (label, mode) in enumerate(ENGINE_OPTIONS):
            self.engine_combo.addItem(label, mode)
            if mode == initial_engine:
                selected_idx = idx
        self.engine_combo.setCurrentIndex(selected_idx)
        self.engine_combo.currentIndexChanged.connect(self._on_engine_changed)
        eng_layout.addWidget(self.engine_combo)
        right_layout.addWidget(eng_group)

        # 3. Real-time Metrics
        metrics_group = QGroupBox("实时分析指标")
        m_layout = QVBoxLayout(metrics_group)

        cards_grid = QGridLayout()
        self.fps_val = self._make_metric_card(cards_grid, 0, 0, "FPS")
        self.latency_val = self._make_metric_card(cards_grid, 0, 1, "推理耗时 (ms)")
        self.hands_val = self._make_metric_card(cards_grid, 1, 0, "检测手数")
        self.handed_val = self._make_metric_card(cards_grid, 1, 1, "主手左右手")
        m_layout.addLayout(cards_grid)

        self.gesture_badge = QLabel("主手势：等待检测")
        self.gesture_badge.setObjectName("gestureBadge")
        self.gesture_badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.gesture_badge.setWordWrap(True)
        m_layout.addWidget(self.gesture_badge)

        self.secondary_label = QLabel("辅助信息：-")
        self.secondary_label.setStyleSheet("color: #9db0c5; font-size: 12px;")
        self.secondary_label.setWordWrap(True)
        m_layout.addWidget(self.secondary_label)

        right_layout.addWidget(metrics_group)

        # 4. Finger Flexion & Pinch
        finger_group = QGroupBox("手指弯曲角度 & 捏合比")
        f_grid = QGridLayout(finger_group)
        f_grid.setSpacing(6)

        self._finger_bars: dict[str, QProgressBar] = {}
        self._finger_states: dict[str, QLabel] = {}
        for row, key in enumerate(("Thumb", "Index", "Middle", "Ring", "Pinky")):
            f_grid.addWidget(QLabel(FINGER_ZH[key]), row, 0)
            bar = QProgressBar()
            bar.setRange(0, 180)
            bar.setValue(0)
            bar.setFormat("%v°")
            self._finger_bars[key] = bar
            f_grid.addWidget(bar, row, 1)
            st = QLabel("-")
            st.setMinimumWidth(42)
            st.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self._finger_states[key] = st
            f_grid.addWidget(st, row, 2)

        f_grid.addWidget(QLabel("捏合比:"), 5, 0)
        self.pinch_label = QLabel("-")
        self.pinch_label.setStyleSheet("color: #ffd166; font-weight: 600;")
        f_grid.addWidget(self.pinch_label, 5, 1, 1, 2)

        right_layout.addWidget(finger_group)

        # 5. Dynamic Gesture Event Timeline
        evt_group = QGroupBox("动态手势事件时间轴 (HaGRIDv2)")
        evt_layout = QVBoxLayout(evt_group)
        self.event_list = QListWidget()
        self.event_list.setMinimumHeight(135)
        evt_layout.addWidget(self.event_list)

        clear_btn = QPushButton("清空事件记录")
        clear_btn.clicked.connect(self.event_list.clear)
        evt_layout.addWidget(clear_btn)
        right_layout.addWidget(evt_group)

        right_layout.addStretch(1)
        right_scroll.setWidget(right_panel)
        splitter.addWidget(right_scroll)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 1)

    def _make_metric_card(self, grid: QGridLayout, row: int, col: int, title: str) -> QLabel:
        box = QWidget()
        box.setStyleSheet(
            "background-color: #111720; border: 1px solid #263242; border-radius: 8px;"
        )
        vbox = QVBoxLayout(box)
        vbox.setContentsMargins(10, 8, 10, 8)
        vbox.setSpacing(2)
        cap = QLabel(title)
        cap.setObjectName("metricCaption")
        cap.setStyleSheet("border: none;")
        val = QLabel("-")
        val.setObjectName("metricValue")
        val.setStyleSheet("border: none;")
        vbox.addWidget(cap)
        vbox.addWidget(val)
        grid.addWidget(box, row, col)
        return val

    def _stop_stream(self) -> None:
        self._timer.stop()
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        self._is_camera = False
        self.cam_btn.setText("开启摄像头")
        self.cam_btn.setObjectName("primaryBtn")
        self.cam_btn.setStyle(self.cam_btn.style())

    def _toggle_camera(self) -> None:
        if self._cap is not None and self._is_camera:
            self._stop_stream()
            self.status_bar_label.setText("摄像头已停止")
            return

        self._stop_stream()
        cam_idx = int(self.cam_combo.currentData())
        cap = cv2.VideoCapture(cam_idx)
        if not cap.isOpened():
            QMessageBox.warning(self, "摄像头错误", f"无法打开摄像头 #{cam_idx}。")
            return

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        self._cap = cap
        self._is_camera = True
        self._static_frame_bgr = None
        self._stream_fps = 30.0
        self._frame_idx = 0
        self.pipeline.reset()
        self.visualizer.reset()
        self.cam_btn.setText("停止摄像头")
        self.cam_btn.setObjectName("dangerBtn")
        self.cam_btn.setStyle(self.cam_btn.style())
        self._timer.start(15)
        self.status_bar_label.setText(f"实时摄像头 #{cam_idx} 运行中 | 引擎: {self.pipeline.mode.upper()}")

    def load_image(self, path_str: str) -> bool:
        img = cv2.imread(path_str)
        if img is None:
            QMessageBox.warning(self, "读取失败", f"无法读取图片：{path_str}")
            return False
        self._stop_stream()
        self._static_frame_bgr = img
        self.pipeline.reset()
        self.visualizer.reset()
        self._analyze_and_render(img, is_stream=False)
        self.status_bar_label.setText(f"已加载图片: {pathlib.Path(path_str).name} | 引擎: {self.pipeline.mode.upper()}")
        return True

    def open_image_dialog(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "选择图片",
            "",
            "Images (*.png *.jpg *.jpeg *.bmp *.webp);;All Files (*)",
        )
        if path:
            self.load_image(path)

    def load_video(self, path_str: str) -> bool:
        cap = cv2.VideoCapture(path_str)
        if not cap.isOpened():
            QMessageBox.warning(self, "读取失败", f"无法打开视频或 GIF：{path_str}")
            return False
        self._stop_stream()
        self._cap = cap
        self._is_camera = False
        self._static_frame_bgr = None
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not fps or np.isnan(fps) or fps <= 1.0:
            fps = 24.0
        self._stream_fps = float(fps)
        self._frame_idx = 0
        self.pipeline.reset()
        self.visualizer.reset()
        interval = max(10, int(round(1000.0 / min(self._stream_fps, 60.0))))
        self._timer.start(interval)
        self.status_bar_label.setText(f"正在播放: {pathlib.Path(path_str).name} | 引擎: {self.pipeline.mode.upper()}")
        return True

    def open_video_dialog(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "选择视频或 GIF",
            "",
            "Videos/GIF (*.mp4 *.avi *.mov *.mkv *.gif);;All Files (*)",
        )
        if path:
            self.load_video(path)

    def set_engine_mode(self, mode: str) -> None:
        for idx in range(self.engine_combo.count()):
            if self.engine_combo.itemData(idx) == mode:
                self.engine_combo.setCurrentIndex(idx)
                return

    def _on_engine_changed(self) -> None:
        mode = str(self.engine_combo.currentData())
        self.pipeline.set_mode(mode)
        self.visualizer.reset()
        self.status_bar_label.setText(f"已切换引擎: {mode.upper()}")
        if self._static_frame_bgr is not None:
            self._analyze_and_render(self._static_frame_bgr, is_stream=False)

    def _on_timer_tick(self) -> None:
        if self._cap is None:
            return
        ret, frame = self._cap.read()
        if not ret or frame is None:
            if not self._is_camera:
                self._stop_stream()
                self.status_bar_label.setText("视频播放结束")
            return
        if self._is_camera and self.flip_check.isChecked():
            frame = cv2.flip(frame, 1)
        ts_ms = int(round((self._frame_idx / max(self._stream_fps, 1.0)) * 1000.0))
        self._frame_idx += 1
        self._analyze_and_render(frame, is_stream=True, timestamp_ms=ts_ms)

    def _analyze_and_render(
        self,
        frame_bgr: np.ndarray,
        is_stream: bool,
        timestamp_ms: int | None = None,
    ) -> None:
        result = self.pipeline.analyze_frame(
            frame_bgr,
            is_stream=is_stream,
            timestamp_ms=timestamp_ms,
        )
        annotated = self.visualizer.draw(frame_bgr, result)
        self._last_result = result
        self._last_annotated_bgr = annotated
        self._display_frame(annotated)
        self._update_telemetry(result)

    def _display_frame(self, frame_bgr: np.ndarray) -> None:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qimg = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888).copy()
        pixmap = QPixmap.fromImage(qimg)
        target_size = self.canvas_label.size()
        if target_size.width() > 32 and target_size.height() > 32:
            pixmap = pixmap.scaled(
                target_size,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        self.canvas_label.setPixmap(pixmap)

    def _update_telemetry(self, result: FrameAnalysisResult) -> None:
        self.fps_val.setText(f"{result.fps:.1f}")
        self.latency_val.setText(f"{result.inference_ms:.1f}")
        self.hands_val.setText(str(len(result.hands)))

        if result.hands:
            primary = result.hands[0]
            self.handed_val.setText(primary.handedness or "-")
            self.gesture_badge.setText(
                f"#{primary.hand_id}  {primary.gesture_zh} ({primary.static_gesture})  "
                f"{primary.confidence * 100:.0f}%"
            )
            if primary.secondary_gesture:
                self.secondary_label.setText(
                    f"辅助识别 (MediaPipe): {primary.secondary_gesture} "
                    f"({primary.secondary_confidence * 100:.0f}%) | 来源: {primary.source}"
                )
            else:
                self.secondary_label.setText(f"当前来源引擎: {primary.source}")

            finger_map = {f.name: f for f in primary.fingers}
            for key in ("Thumb", "Index", "Middle", "Ring", "Pinky"):
                fm = finger_map.get(key)
                if fm is not None:
                    self._finger_bars[key].setValue(int(round(fm.angle_deg)))
                    self._finger_states[key].setText("伸直" if fm.is_extended else "弯曲")
                    self._finger_states[key].setStyleSheet(
                        "color: #4fd1a5; font-weight: 600;"
                        if fm.is_extended
                        else "color: #f4a261;"
                    )
                else:
                    self._finger_bars[key].setValue(0)
                    self._finger_states[key].setText("-")
                    self._finger_states[key].setStyleSheet("color: #7d8da1;")

            if primary.pinch_ratio is not None:
                tag = " (已捏合)" if primary.pinch_ratio < 0.28 else ""
                self.pinch_label.setText(f"{primary.pinch_ratio:.3f}{tag}")
            else:
                self.pinch_label.setText("-")
        else:
            self.handed_val.setText("-")
            self.gesture_badge.setText("主手势：未检测到手部")
            self.secondary_label.setText("辅助信息：-")
            for key in ("Thumb", "Index", "Middle", "Ring", "Pinky"):
                self._finger_bars[key].setValue(0)
                self._finger_states[key].setText("-")
                self._finger_states[key].setStyleSheet("color: #7d8da1;")
            self.pinch_label.setText("-")

        for evt in result.dynamic_events:
            stamp = datetime.datetime.now().strftime("%H:%M:%S")
            self.event_list.insertItem(
                0,
                f"[{stamp}] 手#{evt.track_id} → {evt.event_zh} ({evt.event_name})",
            )
        while self.event_list.count() > 80:
            self.event_list.takeItem(self.event_list.count() - 1)

    def _save_snapshot(self) -> None:
        if self._last_annotated_bgr is None:
            QMessageBox.information(self, "提示", "当前没有可保存的分析画面。")
            return
        path, _ = QFileDialog.getSaveFileName(
            self,
            "保存标注截图",
            "gesture_snapshot.png",
            "PNG Image (*.png);;JPEG Image (*.jpg)",
        )
        if path:
            cv2.imwrite(path, self._last_annotated_bgr)
            self.status_bar_label.setText(f"截图已保存至: {path}")

    def _export_json(self) -> None:
        if self._last_result is None:
            QMessageBox.information(self, "提示", "当前没有可导出的分析数据。")
            return
        path, _ = QFileDialog.getSaveFileName(
            self,
            "导出 JSON 分析结果",
            "gesture_analysis.json",
            "JSON Files (*.json)",
        )
        if path:
            pathlib.Path(path).write_text(
                json.dumps(self._last_result.to_dict(), ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            self.status_bar_label.setText(f"JSON 已导出至: {path}")

    def closeEvent(self, event) -> None:
        self._stop_stream()
        self.pipeline.close()
        super().closeEvent(event)


def main() -> int:
    if "--smoke-test" in sys.argv:
        import os

        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        out_path: str | None = None
        if "--smoke-test-out" in sys.argv:
            idx = sys.argv.index("--smoke-test-out")
            if idx + 1 < len(sys.argv):
                out_path = sys.argv[idx + 1]

        app = QApplication([sys.argv[0]])
        window = HandGestureStudio(initial_engine="fusion")
        try:
            dummy = np.zeros((240, 320, 3), dtype=np.uint8)
            for mode in ("fusion", "hagrid", "mediapipe"):
                window.set_engine_mode(mode)
                window.pipeline.analyze_frame(dummy, is_stream=False)
            summary = "SMOKE_TEST_OK\n"
            if out_path:
                pathlib.Path(out_path).write_text(summary, encoding="utf-8")
            print("[SMOKE_TEST_OK]")
            return 0
        finally:
            window.close()

    app = QApplication(sys.argv)
    window = HandGestureStudio()
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
