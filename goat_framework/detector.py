"""Goat detection + tracking wrapper around Ultralytics YOLO + ByteTrack."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, List, Optional

import numpy as np

from .config import Config
from .utils import BBox, clip_bbox


@dataclass
class Detection:
    track_id: int
    bbox: BBox            # (x1, y1, x2, y2) in pixels
    confidence: float
    class_id: int


class GoatDetector:
    """Thin wrapper that yields per-frame tracked detections.

    Supports three Ultralytics backends via ``cfg.detector_backend``:

    - ``"yolo"``:        standard YOLO11 (COCO classes only).
    - ``"yolo-world"``:  open-vocabulary YOLO — pass any text prompts via
                         ``cfg.detector_prompts`` (e.g. ``["goat"]``). This is
                         the recommended choice for exotic breeds like Sirohi
                         that are not in COCO. Weights auto-downloaded.
    - ``"rtdetr"``:      RT-DETR transformer detector.
    """

    def __init__(self, cfg: Config):
        # Import lazily so `--help` etc. do not require torch installed.
        self.cfg = cfg
        backend = getattr(cfg, "detector_backend", "yolo").lower()
        self.backend = backend
        self._use_class_filter = True  # only for plain YOLO / COCO

        if backend == "yolo-world":
            from ultralytics import YOLOWorld
            self.model = YOLOWorld(cfg.model)
            prompts = list(cfg.detector_prompts) or ["goat"]
            self.model.set_classes(prompts)
            self._use_class_filter = False
        elif backend == "rtdetr":
            from ultralytics import RTDETR
            self.model = RTDETR(cfg.model)
            self._use_class_filter = False
        else:  # "yolo"
            from ultralytics import YOLO
            self.model = YOLO(cfg.model)

    def stream(self, video_path: str) -> Iterator[tuple[int, np.ndarray, List[Detection]]]:
        """Yield (frame_index, frame_bgr, detections) for each frame."""
        kwargs = dict(
            source=video_path,
            stream=True,
            persist=True,
            tracker=self.cfg.tracker,
            conf=self.cfg.detection_conf,
            iou=self.cfg.detection_iou,
            imgsz=self.cfg.imgsz,
            device=self.cfg.device or None,
            verbose=False,
        )
        # Only the plain YOLO/COCO backend needs class filtering; YOLO-World
        # already restricts to the given text prompts and RT-DETR uses all
        # classes it was trained on.
        if self._use_class_filter:
            kwargs["classes"] = list(self.cfg.target_class_ids)

        results = self.model.track(**kwargs)

        for frame_idx, res in enumerate(results):
            if self.cfg.max_frames is not None and frame_idx >= self.cfg.max_frames:
                break
            frame = res.orig_img
            h, w = frame.shape[:2]
            detections = self._parse(res, w, h)
            yield frame_idx, frame, detections

    @staticmethod
    def _parse(res, w: int, h: int) -> List[Detection]:
        out: List[Detection] = []
        if res.boxes is None or res.boxes.id is None:
            return out
        ids = res.boxes.id.int().cpu().tolist()
        xyxy = res.boxes.xyxy.cpu().numpy()
        confs = res.boxes.conf.cpu().numpy()
        clses = res.boxes.cls.int().cpu().tolist()
        for tid, box, conf, cls in zip(ids, xyxy, confs, clses):
            x1, y1, x2, y2 = clip_bbox(tuple(box.astype(int)), w, h)
            out.append(Detection(int(tid), (x1, y1, x2, y2), float(conf), int(cls)))
        return out
