# Hand Gesture Vision Studio

基于 GitHub 热门开源视觉模型调研后搭建的 **双引擎实时手势分析项目**（CPU 友好，无需 NVIDIA 独显即可实时运行）：

1. **HaGRIDv2 Dynamic Gestures ([ai-forever/dynamic_gestures](https://github.com/ai-forever/dynamic_gestures))**  
   纯 ONNX Runtime（`hand_detector.onnx` + `crops_classifier.onnx`，约 1.6 MB）+ OC-SORT 卡尔曼追踪，支持 **45 种细粒度静态手势 + 24 种动态交互事件**（滑动、快速滑动、缩放、拖拽/释放、点击/双击）。
2. **Google MediaPipe Tasks ([google-ai-edge/mediapipe](https://github.com/google-ai-edge/mediapipe))**  
   现代官方 Tasks API `GestureRecognizer`（`gesture_recognizer.task`，约 8.0 MB），提供 **21 个 2D/3D 手部关键点、左右手判断、7 类内置手势**，并附加纯 NumPy **手指弯曲角度、伸直状态与捏合比（Pinch Ratio）** 几何分析。

完整调研对比见 [MODELS_SURVEY.md](./MODELS_SURVEY.md)。

## 目录结构

```text
hand_gesture_vision/
├── app_gui.py                  # PyQt6 深色桌面可视化工作室
├── cli_demo.py                 # 命令行推理工具（摄像头 / 视频 / GIF / 图片）
├── download_models.py          # 模型权重校验与下载脚本
├── requirements.txt            # Python 依赖清单
├── MODELS_SURVEY.md            # GitHub 热门手势模型调研报告
├── models/
│   └── gesture_recognizer.task # MediaPipe 官方手势识别模型
├── third_party/
│   └── dynamic_gestures/       # ai-forever/dynamic_gestures 官方仓库与 ONNX 权重
└── src/
    ├── engines/
    │   ├── base.py             # 统一数据结构与 JSON 序列化
    │   ├── labels.py           # 中英文手势/动态事件映射表
    │   ├── mediapipe_engine.py # MediaPipe Tasks 21点3D骨架与几何分析引擎
    │   ├── hagrid_engine.py    # HaGRIDv2 ONNX + OC-SORT 静态/动态引擎
    │   └── fusion_engine.py    # 双引擎 IoU 融合门面（fusion / hagrid / mediapipe）
    └── utils/
        └── visualizer.py       # OpenCV 骨架、边界框、事件横幅与 HUD 绘制
```

## 快速启动

### 1. 激活虚拟环境

```bash
cd /home/cy/桌面/Antigravity-workplace/hand_gesture_vision（双引擎手势识别工作室）
source .venv/bin/activate
```

如需重新下载或校验模型：

```bash
python download_models.py
```

### 2. 启动 PyQt6 桌面工作室（推荐）

```bash
python app_gui.py
```

支持功能：
- 打开/关闭本地摄像头（支持镜像翻转与摄像头编号切换）
- 导入单张图片或视频/GIF 文件进行分析
- 实时切换三种引擎：`双引擎融合 (Fusion)` / `HaGRIDv2 动态手势 (ONNX)` / `MediaPipe 21点3D骨架`
- 实时遥测：FPS、推理耗时 (ms)、检测手数、主手势及置信度、左右手判断
- 手指弯曲角度与捏合比可视化进度条
- 动态手势事件时间轴与一键清空、截图保存、JSON 结果导出

### 3. 命令行 CLI 推理

```bash
# 摄像头实时双引擎分析（按键 1/2/3 切换引擎，q 退出）
python cli_demo.py --source 0 --engine fusion --flip

# 无界面处理动态 GIF/视频并导出标注视频和 JSON
python cli_demo.py \
  --source third_party/dynamic_gestures/images/swipe_left_right.gif \
  --engine fusion \
  --headless \
  --output outputs/swipe_fusion.mp4 \
  --save-json outputs/swipe_fusion.json

# 单张图片分析
python cli_demo.py --source path/to/hand.jpg --engine mediapipe --output outputs/result.jpg
```

## 说明

- 项目中已适配现代 `onnxruntime`（直接指定 `providers=["CPUExecutionProvider"]`）与新版 `mediapipe` Tasks API（不再依赖已废弃的 `mp.solutions`）。
- 依赖包含 `numpy`, `scipy`, `filterpy`, `onnxruntime`, `opencv-python`, `mediapipe`, `PyQt6`。
