"""Download and verify pretrained model weights for the dual-engine gesture pipeline."""

from __future__ import annotations

import pathlib
import subprocess
import sys
import urllib.request

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent
MODELS_DIR = PROJECT_ROOT / "models"
THIRD_PARTY_DIR = PROJECT_ROOT / "third_party"
DYNAMIC_GESTURES_DIR = THIRD_PARTY_DIR / "dynamic_gestures"

MEDIAPIPE_TASK_URL = (
    "https://storage.googleapis.com/mediapipe-models/gesture_recognizer/"
    "gesture_recognizer/float16/latest/gesture_recognizer.task"
)
MEDIAPIPE_TASK_PATH = MODELS_DIR / "gesture_recognizer.task"
DYNAMIC_GESTURES_REPO = "https://github.com/ai-forever/dynamic_gestures.git"


def ensure_mediapipe_model() -> pathlib.Path:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    if MEDIAPIPE_TASK_PATH.exists() and MEDIAPIPE_TASK_PATH.stat().st_size > 1_000_000:
        print(f"[OK] MediaPipe model already exists: {MEDIAPIPE_TASK_PATH}")
        return MEDIAPIPE_TASK_PATH

    print(f"[DL] Downloading MediaPipe GestureRecognizer to {MEDIAPIPE_TASK_PATH} ...")
    urllib.request.urlretrieve(MEDIAPIPE_TASK_URL, MEDIAPIPE_TASK_PATH)
    size_mb = MEDIAPIPE_TASK_PATH.stat().st_size / (1024 * 1024)
    print(f"[OK] Downloaded {MEDIAPIPE_TASK_PATH.name} ({size_mb:.2f} MB)")
    return MEDIAPIPE_TASK_PATH


def ensure_dynamic_gestures_repo() -> pathlib.Path:
    THIRD_PARTY_DIR.mkdir(parents=True, exist_ok=True)
    detector = DYNAMIC_GESTURES_DIR / "models" / "hand_detector.onnx"
    classifier = DYNAMIC_GESTURES_DIR / "models" / "crops_classifier.onnx"

    if detector.exists() and classifier.exists():
        print(f"[OK] HaGRIDv2 dynamic_gestures ONNX models verified in {DYNAMIC_GESTURES_DIR / 'models'}")
        return DYNAMIC_GESTURES_DIR

    if not DYNAMIC_GESTURES_DIR.exists():
        print(f"[CLONE] Cloning {DYNAMIC_GESTURES_REPO} ...")
        subprocess.run(
            ["git", "clone", "--depth=1", DYNAMIC_GESTURES_REPO, str(DYNAMIC_GESTURES_DIR)],
            check=True,
        )

    if not (detector.exists() and classifier.exists()):
        raise FileNotFoundError(
            f"Expected ONNX models missing under {DYNAMIC_GESTURES_DIR / 'models'}"
        )

    print(f"[OK] Cloned and verified HaGRIDv2 dynamic_gestures models.")
    return DYNAMIC_GESTURES_DIR


def main() -> int:
    ensure_mediapipe_model()
    ensure_dynamic_gestures_repo()
    print("[DONE] All required model assets are ready.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
