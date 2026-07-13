"""Central configuration for the GOAT pipeline.

Weight extraction has been removed — this framework now only reads the
number painted on the goat's body.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple


@dataclass
class Config:
    # ------------------------------------------------------------------ #
    # Detection / tracking
    # ------------------------------------------------------------------ #
    # If True: skip YOLO entirely and treat the whole frame as one goat.
    # Best for videos where a single goat fills most of the frame — avoids
    # detector misses on exotic breeds (Sirohi, Boer, etc.).
    no_detector: bool = True

    # Detector backend when no_detector=False.
    #   "yolo"       — standard Ultralytics YOLO (COCO classes only).
    #   "yolo-world" — OPEN-VOCABULARY, driven by ``detector_prompts``.
    #   "rtdetr"     — Transformer-based Real-Time DETR.
    detector_backend: str = "yolo-world"
    detector_prompts: Tuple[str, ...] = ("goat", "sheep")

    model: str = "yolov8s-worldv2.pt"
    # sheep(18), cow(19), horse(17), dog(16), bird(14), cat(15) — used only
    # by the "yolo" backend.
    target_class_ids: Tuple[int, ...] = (14, 15, 16, 17, 18, 19)
    detection_conf: float = 0.15
    detection_iou: float = 0.5
    tracker: str = "bytetrack.yaml"
    device: str = ""                   # "" = auto, "cpu", "0" for GPU 0
    imgsz: int = 960
    # When detector is active but finds nothing for this many consecutive
    # frames, fall back to whole-frame OCR.
    empty_frame_fallback: int = 5

    # ------------------------------------------------------------------ #
    # Body-number OCR
    # ------------------------------------------------------------------ #
    # Larger "server" PP-OCRv4 weights — slower but noticeably more
    # accurate on painted scene text. Set False for the mobile model.
    paddle_server_model: bool = True

    body_ocr_every_n_frames: int = 3
    body_ocr_min_conf: float = 0.55
    body_ocr_max_digits: int = 4
    body_ocr_pad_ratio: float = 0.05
    # Torso crop — numbers are painted on side/back, never on head/legs.
    body_torso_x: tuple[float, float] = (0.15, 0.90)
    body_torso_y: tuple[float, float] = (0.15, 0.80)
    # Rotation augmentation for tilted/moving goats.
    body_ocr_rotations: tuple[int, ...] = (0, -12, 12)
    # Try HSV saturation / paint-color preprocessing variants in addition
    # to CLAHE — usually helps on bright-paint livestock marks.
    body_ocr_paint_mask: bool = True

    # Confidence gates on the final per-goat number. A track/goat only gets
    # a ``final_number`` when its winning digit sequence was observed at
    # least this many times AND won this share of the vote.
    number_min_observations: int = 2
    number_min_stability: float = 0.5

    # ------------------------------------------------------------------ #
    # Deduplication
    # ------------------------------------------------------------------ #
    # Each source video contains exactly ONE unique goat.
    single_goat_mode: bool = True

    dedup_absorb_unnamed: bool = True
    dedup_min_unnamed_frames: int = 15

    # ------------------------------------------------------------------ #
    # Reports / snapshots
    # ------------------------------------------------------------------ #
    save_snapshots: bool = True
    snapshot_dir: str = "snapshots"
    html_report: bool = True
    excel_report: bool = True

    # ------------------------------------------------------------------ #
    # Output / rendering
    # ------------------------------------------------------------------ #
    draw_boxes: bool = True
    draw_track_ids: bool = True
    draw_number: bool = True
    output_fps: float | None = None
    jsonl_filename: str = "frames.jsonl"
    csv_filename: str = "goats.csv"
    video_filename: str = "annotated.mp4"

    # ------------------------------------------------------------------ #
    # Performance / debugging
    # ------------------------------------------------------------------ #
    frame_stride: int = 1
    ocr_debug: bool = False
    ocr_debug_dir: str = "ocr_debug"

    max_frames: int | None = None

    def as_dict(self) -> dict:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}

    # ------------------------------------------------------------------ #
    # YAML / JSON I/O
    # ------------------------------------------------------------------ #
    @classmethod
    def from_file(cls, path: str) -> "Config":
        import json
        from pathlib import Path
        text = Path(path).read_text(encoding="utf-8")
        if path.lower().endswith((".yaml", ".yml")):
            try:
                import yaml
            except ImportError as exc:
                raise ImportError("pyyaml is required for YAML configs: pip install pyyaml") from exc
            data = yaml.safe_load(text) or {}
        else:
            data = json.loads(text)
        for name in ("target_class_ids", "detector_prompts",
                     "body_torso_x", "body_torso_y", "body_ocr_rotations"):
            if name in data and isinstance(data[name], list):
                data[name] = tuple(data[name])
        known = set(cls.__dataclass_fields__)
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"Unknown config keys: {sorted(unknown)}")
        return cls(**data)

    def to_file(self, path: str) -> None:
        import json
        from pathlib import Path
        data = self.as_dict()
        if path.lower().endswith((".yaml", ".yml")):
            try:
                import yaml
            except ImportError as exc:
                raise ImportError("pyyaml is required for YAML configs: pip install pyyaml") from exc
            Path(path).write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
        else:
            Path(path).write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")
