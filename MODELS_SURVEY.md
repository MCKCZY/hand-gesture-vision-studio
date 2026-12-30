# GitHub 热门手势分析视觉模型调研报告

> 调研日期：2026-12-30  
> 数据来源：通过 GitHub API (`gh`) 与多维关键词检索实测获取。  
> 本机环境：AMD Ryzen 7 7840HS (16 线程)、30 GB 内存、无 NVIDIA 独显、本地摄像头 `/dev/video0`。

## 1. 候选仓库全景对比

| 类别 | 项目 | Stars | 最近活跃 | 核心能力 | 模型/框架 | CPU 适配度 |
| :--- | :--- | :---: | :---: | :--- | :--- | :---: |
| **综合手势 + 3D关键点** | [google-ai-edge/mediapipe](https://github.com/google-ai-edge/mediapipe) | 38,440 | 2026-12 | 21个 2D/3D 手部关键点、左右手判断、7类内置手势 + 几何分析 | TFLite Tasks (`~8 MB`) | ★★★★★ |
| **大规模静态手势检测** | [hukenovs/hagrid](https://github.com/hukenovs/hagrid) | 1,114 | 2026-10 | HaGRIDv2-1M（108万张、33类静态手势+双手手势），提供 YOLOv10n (mAP 88.2%) / ResNet / ConvNeXt | PyTorch / YOLO (`22 MB+`) | ★★★★☆ |
| **静态+动态交互手势** | [ai-forever/dynamic_gestures](https://github.com/ai-forever/dynamic_gestures) | 132 | 2026-10 | HaGRIDv2 原班团队官方动态手势库：**45种细粒度静态手势 + 24种动态交互事件**（滑动/快滑/缩放/拖拽/点击） | 纯 ONNX (`~1.6 MB`) + OC-SORT | ★★★★★ |
| **轻量关键点+自定义MLP** | [Kazuhito00/hand-gesture-recognition-using-mediapipe](https://github.com/Kazuhito00/hand-gesture-recognition-using-mediapipe) | 782 | 2023-04 | 21点骨架 + 轻量 MLP，适合现场采集样本快速训练自定义手势 | MediaPipe + TFLite/MLP | ★★★★★ |
| **纯 ONNX 去 MediaPipe** | [PINTO0309/hand-gesture-recognition-using-onnx](https://github.com/PINTO0309/hand-gesture-recognition-using-onnx) | 97 | 2026-01 | 用纯 ONNX 替代 MediaPipe 流程，支持多手掌检测与简单追踪 | ONNX Runtime | ★★★★★ |
| **全身/双手高精度关键点** | [open-mmlab/mmpose](https://github.com/open-mmlab/mmpose) | 8,164 | 2026-12 | RTMPose / RTMW / DWPose 133点全身+双手关键点工具箱 | PyTorch / OpenMMLab | ★★★☆☆ |
| **轻量免 MMCV 部署库** | [Tau-J/rtmlib](https://github.com/Tau-J/rtmlib) | 723 | 2026-11 | 免装 mmcv/mmpose，用 ONNX/OpenVINO 直接跑 RTMPose/DWPose/RTMW | ONNX Runtime | ★★★★☆ |
| **视频动态手势 (3DCNN)** | [ahmetgunduz/Real-time-GesRec](https://github.com/ahmetgunduz/Real-time-GesRec) | 703 | 2022-12 | 基于 EgoGesture / NvGesture / Jester 的 3D CNN 动态手势识别 | PyTorch | ★★☆☆☆ |
| **3D 手部网格重建 (CVPR'24)** | [geopavlakos/hamer](https://github.com/geopavlakos/hamer) | 1,243 | 2026-02 | ViT 大模型单目重建 MANO 3D 手部网格，抗遮挡极强 | PyTorch ViT + MANO | ★★☆☆☆ |
| **3D 手部重建 (CVPR'25)** | [rolpotamias/WiLoR](https://github.com/rolpotamias/WiLoR) | 784 | 2026-04 | 端到端多手定位与 3D 网格重建（社区有简化版 `warmshao/WiLoR-mini`） | PyTorch ViT + MANO | ★★☆☆☆ |
| **Web / 跨平台全能** | [vladmandic/human](https://github.com/vladmandic/human) | 3,439 | 2025-12 | 浏览器端人脸/姿态/3D手部追踪与手势识别 | TF.js / WebGL | ★★★★☆ |
| **骨骼图卷积手势** | [liujf69/TD-GCN-Gesture](https://github.com/liujf69/TD-GCN-Gesture) | 116 | 2025-03 | TMM 2024 时间解耦图卷积网络（Skeleton-based） | PyTorch | ★★★☆☆ |

## 2. 本项目选型决策

考虑到本机为 **Ryzen 7 7840HS CPU（无 NVIDIA 独显）**，本项目最终采用 **双引擎融合方案**：

1. **HaGRIDv2 Dynamic Gestures (`ai-forever/dynamic_gestures`)**：仅 ~1.6 MB 的纯 ONNX 模型，结合 OC-SORT 追踪与规则状态机，即可实现 **45 类细粒度静态手势 + 24 种动态交互事件**，CPU 推理极快。
2. **Google MediaPipe Tasks (`gesture_recognizer.task`)**：约 8.4 MB 的官方现代 Tasks API 模型，提供 **21 个 2D/3D 手部关键点、左右手判断、7 类内置手势**，并在其基础上增加纯 NumPy 的 **手指弯曲角度、伸直状态、捏合距离比（Pinch Ratio）** 几何分析。
3. **IoU 融合层**：在 `fusion` 模式下按边界框 IoU 关联同一只手的 HaGRIDv2 轨迹/细粒度手势与 MediaPipe 3D 骨架/角度信息；同时支持一键切换为纯 `hagrid` 或纯 `mediapipe` 模式。

## 3. 后续扩展建议

- **如需更大静态手势检测模型**：可直接从 `hukenovs/hagrid` 下载 `YOLOv10n_gestures.pt` (~22 MB) 做检测扩展。
- **如需离线高精度 3D 手部网格**：可另开环境测试 `warmshao/WiLoR-mini` 或 `geopavlakos/hamer`。
- **如需自定义业务手势**：可采集 MediaPipe 21 点归一化坐标，参考 `Kazuhito00` 方案训练轻量 MLP/SVM 分类器。
