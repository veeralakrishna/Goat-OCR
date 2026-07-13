"""Framework-wide constants and environment setup.

Imported for its side effect: sets PaddlePaddle stability flags **before** any
`paddle` / `paddleocr` module is loaded. Keep this module import-cheap — do
NOT import cv2, torch, paddle, etc. here.
"""

from __future__ import annotations

import os

# --------------------------------------------------------------------------- #
# PaddlePaddle 3.x stability flags
# --------------------------------------------------------------------------- #
# Workaround for the OneDNN / PIR executor crash on painted-digit OCR:
#   (Unimplemented) ConvertPirAttribute2RuntimeAttribute not support
#   [pir::ArrayAttribute<pir::DoubleAttribute>] (onednn_instruction.cc:118)
#
# `setdefault` means a real shell env var (or one set in a .env file that was
# already loaded) will still win — you can override per-run without editing
# this file.
PADDLE_ENV: dict[str, str] = {
    "FLAGS_use_mkldnn": "0",
    "FLAGS_enable_pir_in_executor": "0",
    # Uncomment to force CPU:
    # "CUDA_VISIBLE_DEVICES": "-1",
    # Quiet Paddle glog spam:
    # "GLOG_minloglevel": "3",
}

for _k, _v in PADDLE_ENV.items():
    os.environ.setdefault(_k, _v)


# --------------------------------------------------------------------------- #
# Default output filenames (kept in one place so callers can override).
# --------------------------------------------------------------------------- #
DEFAULT_CSV = "goats.csv"
DEFAULT_JSON = "goats.json"
DEFAULT_XLSX = "goats.xlsx"
DEFAULT_JSONL = "frames.jsonl"
DEFAULT_VIDEO = "annotated.mp4"
DEFAULT_SNAPSHOT_DIR = "snapshots"
