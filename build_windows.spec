# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for building HandGestureStudio Windows x64 portable folder."""

from PyInstaller.utils.hooks import collect_all

mp_datas, mp_binaries, mp_hidden = collect_all("mediapipe")
ort_datas, ort_binaries, ort_hidden = collect_all("onnxruntime")

datas = [
    ("models/gesture_recognizer.task", "models"),
    ("third_party/dynamic_gestures/models/hand_detector.onnx", "third_party/dynamic_gestures/models"),
    ("third_party/dynamic_gestures/models/crops_classifier.onnx", "third_party/dynamic_gestures/models"),
    ("third_party/dynamic_gestures/ocsort", "third_party/dynamic_gestures/ocsort"),
    ("third_party/dynamic_gestures/utils", "third_party/dynamic_gestures/utils"),
] + mp_datas + ort_datas

binaries = mp_binaries + ort_binaries

hiddenimports = [
    "ocsort",
    "ocsort.association",
    "ocsort.kalmanboxtracker",
    "ocsort.kalmanfilter",
    "utils",
    "utils.action_controller",
    "utils.box_utils_numpy",
    "utils.enums",
    "utils.hand",
    "filterpy.common",
    "filterpy.stats",
    "filterpy.kalman",
    "scipy.spatial.distance",
    "scipy.optimize",
    "cv2",
] + mp_hidden + ort_hidden

a = Analysis(
    ["app_gui.py"],
    pathex=[".", "third_party/dynamic_gestures"],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["tkinter", "PyQt5", "PySide6", "IPython", "pytest"],
    noarchive=False,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="HandGestureStudio",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="HandGestureStudio",
)
