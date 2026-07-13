"""End-to-end pipeline: detection + tracking + body-number OCR + rendering + IO."""

from __future__ import annotations

import contextlib
import csv
import json
import logging
import os
import re
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
from tqdm import tqdm

from .aggregation import Aggregator
from .config import Config
from .detector import Detection, GoatDetector
from .ocr import configure_paddle_server, read_body_number, torso_crop
from .report import write_report
from .excel_export import write_goats_xlsx
from .utils import BBox, bbox_area, clip_bbox, color_for_id, draw_label, pad_bbox


log = logging.getLogger(__name__)

_UNSAFE_FS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


def _safe_filename(name: str) -> str:
    return _UNSAFE_FS.sub("_", str(name)) or "unknown"


class GoatPipeline:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self._log_device()
        configure_paddle_server(cfg.paddle_server_model)
        self.detector: Optional[GoatDetector] = None
        if not cfg.no_detector:
            self.detector = GoatDetector(cfg)
            log.info("Detector backend: %s (weights=%s, prompts=%s)",
                     cfg.detector_backend, cfg.model,
                     cfg.detector_prompts if cfg.detector_backend == "yolo-world" else "n/a")
        else:
            log.info("no_detector=True — treating whole frame as one goat.")

    # ------------------------------------------------------------------ #
    @staticmethod
    def _log_device() -> None:
        try:
            import torch  # noqa: WPS433
            if torch.cuda.is_available():
                log.info("CUDA available: %s", torch.cuda.get_device_name(0))
            else:
                log.info("CUDA not available — running on CPU.")
        except Exception:  # pragma: no cover
            log.debug("Could not probe torch for CUDA.")

    # ------------------------------------------------------------------ #
    def run(
        self,
        video_path: str,
        out_dir: str,
        body_roi: Optional[BBox] = None,
    ) -> dict:
        """Process a single video; return a summary dict.

        ``body_roi`` — optional user-drawn region containing the painted
        number. When provided, body OCR runs on this fixed crop instead of
        the detection bbox (auto-fetched from ``roi_settings.json`` by the CLI).
        """
        cfg = self.cfg
        video_path = str(video_path)
        out_dir_p = Path(out_dir)
        out_dir_p.mkdir(parents=True, exist_ok=True)

        src_fps, total_frames, (w, h) = _probe_video(video_path)
        fps = cfg.output_fps or src_fps

        if body_roi is not None:
            body_roi = clip_bbox(body_roi, w, h)
            log.info("Body ROI: %s", body_roi)

        self._write_manifest(out_dir_p, video_path, body_roi, (w, h), src_fps, total_frames)

        video_out = out_dir_p / cfg.video_filename
        writer = cv2.VideoWriter(
            str(video_out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h),
        )
        agg = Aggregator()
        pbar = tqdm(total=total_frames or None, desc=Path(video_path).name, unit="f")

        ocr_debug_dir: Optional[Path] = None
        if cfg.ocr_debug:
            ocr_debug_dir = out_dir_p / cfg.ocr_debug_dir
            ocr_debug_dir.mkdir(parents=True, exist_ok=True)

        stream = self._frame_stream(video_path, w, h)
        empty_streak = 0

        with contextlib.ExitStack() as stack:
            jsonl_fp = stack.enter_context(
                open(out_dir_p / cfg.jsonl_filename, "w", encoding="utf-8")
            )
            stack.callback(writer.release)
            stack.callback(pbar.close)

            for frame_idx, frame, detections in stream:
                pbar.update(1)
                if cfg.frame_stride > 1 and frame_idx % cfg.frame_stride != 0:
                    writer.write(frame)
                    continue

                if not cfg.no_detector:
                    if detections:
                        empty_streak = 0
                    else:
                        empty_streak += 1
                        if empty_streak >= cfg.empty_frame_fallback:
                            detections = [self._whole_frame_detection(w, h)]

                frame_record = {"frame": frame_idx, "goats": []}
                do_body_ocr = detections and (frame_idx % cfg.body_ocr_every_n_frames == 0)

                for det in detections:
                    state = agg.get(det.track_id)
                    state.touch(frame_idx)

                    if do_body_ocr:
                        raw_crop, torso = self._body_crops(frame, det, body_roi, w, h)
                        ocr = read_body_number(
                            torso,
                            min_conf=cfg.body_ocr_min_conf,
                            max_digits=cfg.body_ocr_max_digits,
                            rotations=cfg.body_ocr_rotations,
                            use_paint_mask=cfg.body_ocr_paint_mask,
                        )
                        if ocr is not None:
                            state.observe_number(ocr.text, ocr.confidence,
                                                 frame_idx=frame_idx, crop=raw_crop)
                        if ocr_debug_dir is not None and torso.size:
                            tag = ocr.text if ocr else "none"
                            conf = ocr.confidence if ocr else 0.0
                            fn = f"f{frame_idx:06d}_t{det.track_id}_{tag}_{conf:.2f}.jpg"
                            cv2.imwrite(str(ocr_debug_dir / fn), torso)

                    frame_record["goats"].append({
                        "track_id": det.track_id,
                        "bbox": list(det.bbox),
                        "det_conf": round(det.confidence, 3),
                        "current_number": state.final_number,
                        "number_stability": round(state.number_stability, 3),
                        "observations": state.number_observations,
                    })

                if cfg.draw_boxes:
                    self._render(frame, detections, agg, body_roi)

                writer.write(frame)
                jsonl_fp.write(json.dumps(frame_record) + "\n")

                if detections:
                    top = max(detections, key=lambda d: bbox_area(d.bbox))
                    st = agg.get(top.track_id)
                    num = st.final_number or "?"
                    pbar.set_postfix_str(
                        f"goats={len(detections)} #{num} obs={st.number_observations}")

        # ---- Aggregate ------------------------------------------------- #
        merged = agg.merged_by_number(
            absorb_unnamed=cfg.dedup_absorb_unnamed,
            min_unnamed_frames=cfg.dedup_min_unnamed_frames,
            min_observations=cfg.number_min_observations,
            min_stability=cfg.number_min_stability,
        )
        if cfg.single_goat_mode:
            single = agg.single_goat_record(
                min_observations=cfg.number_min_observations,
                min_stability=cfg.number_min_stability,
            )
            merged = [single] if single is not None else []

        # ---- Snapshots & CSV ------------------------------------------- #
        snap_paths = self._save_snapshots(out_dir_p / cfg.snapshot_dir, merged) \
            if cfg.save_snapshots else {}

        summary = self._write_csv(out_dir_p / cfg.csv_filename, merged, snap_paths)

        json_rows = []
        for row in merged:
            r = {k: v for k, v in row.items() if k != "best_snapshot"}
            r["snapshot"] = snap_paths.get(row["goat_id"])
            json_rows.append(r)
        (out_dir_p / "goats.json").write_text(
            json.dumps({"video": Path(video_path).name, "goats": json_rows},
                       indent=2, default=str),
            encoding="utf-8",
        )

        if cfg.html_report:
            for g in merged:
                g["snapshot_path"] = snap_paths.get(g["goat_id"])
            write_report(
                out_dir=out_dir_p,
                video_name=Path(video_path).name,
                goats=merged,
                annotated_video=cfg.video_filename,
            )

        if cfg.excel_report:
            for g in merged:
                g.setdefault("snapshot_path", snap_paths.get(g["goat_id"]))
            write_goats_xlsx(
                xlsx_path=out_dir_p / "goats.xlsx",
                goats=merged,
                video_name=Path(video_path).name,
            )

        summary["video"] = Path(video_path).name
        summary["out_dir"] = str(out_dir_p.resolve())
        summary["goats"] = json_rows
        log.info("Done: %s", {k: v for k, v in summary.items() if k != "goats"})
        return summary

    # ------------------------------------------------------------------ #
    def _body_crops(
        self, frame: np.ndarray, det: Detection,
        body_roi: Optional[BBox], w: int, h: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (raw_crop_for_snapshot, ocr_input_crop)."""
        cfg = self.cfg
        if body_roi is not None:
            bx1, by1, bx2, by2 = body_roi
            raw = frame[by1:by2, bx1:bx2]
            return raw, raw
        padded = pad_bbox(det.bbox, cfg.body_ocr_pad_ratio, w, h)
        raw = frame[padded[1]:padded[3], padded[0]:padded[2]]
        if det.class_id == -1:  # whole-frame synthetic — no torso sub-crop
            return raw, raw
        return raw, torso_crop(raw, cfg.body_torso_x, cfg.body_torso_y)

    # ------------------------------------------------------------------ #
    def _frame_stream(self, video_path: str, w: int, h: int):
        if self.detector is not None:
            yield from self.detector.stream(video_path)
            return
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise FileNotFoundError(f"Cannot open video: {video_path}")
        idx = 0
        try:
            while True:
                if self.cfg.max_frames is not None and idx >= self.cfg.max_frames:
                    break
                ok, frame = cap.read()
                if not ok:
                    break
                yield idx, frame, [self._whole_frame_detection(w, h)]
                idx += 1
        finally:
            cap.release()

    # ------------------------------------------------------------------ #
    @staticmethod
    def _whole_frame_detection(w: int, h: int) -> Detection:
        return Detection(track_id=1, bbox=(0, 0, w - 1, h - 1),
                         confidence=1.0, class_id=-1)

    # ------------------------------------------------------------------ #
    def _render(
        self,
        frame: np.ndarray,
        detections: List[Detection],
        agg: Aggregator,
        body_roi: Optional[BBox],
    ) -> None:
        cfg = self.cfg
        if body_roi is not None:
            bx1, by1, bx2, by2 = body_roi
            cv2.rectangle(frame, (bx1, by1), (bx2, by2), (0, 255, 120), 2)
            draw_label(frame, "BODY ROI", (bx1, max(0, by1 - 8)), (0, 255, 120), 0.6)

        for det in detections:
            # Skip the whole-frame synthetic bbox — it just draws around the
            # entire frame edge which is ugly and adds no info.
            if det.class_id == -1:
                st = agg.get(det.track_id)
                label = f"#{st.final_number}" if st.final_number else "#?"
                if st.number_observations:
                    label += f" ({st.number_observations})"
                draw_label(frame, label, (10, 30), (58, 166, 255), 0.9)
                continue

            color = color_for_id(det.track_id)
            x1, y1, x2, y2 = det.bbox
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            labels = []
            if cfg.draw_track_ids:
                labels.append(f"ID {det.track_id}")
            if cfg.draw_number:
                st = agg.get(det.track_id)
                labels.append(f"#{st.final_number}" if st.final_number else "#?")
            if labels:
                draw_label(frame, " ".join(labels), (x1, y1), color)

    # ------------------------------------------------------------------ #
    def _write_manifest(
        self, out_dir: Path, video_path: str, body_roi: Optional[BBox],
        size: Tuple[int, int], fps: float, frames: int,
    ) -> None:
        import platform
        manifest = {
            "video": os.path.abspath(video_path),
            "video_size": {"width": size[0], "height": size[1]},
            "source_fps": fps,
            "total_frames": frames,
            "body_roi": (
                {"x1": body_roi[0], "y1": body_roi[1],
                 "x2": body_roi[2], "y2": body_roi[3]}
                if body_roi is not None else None
            ),
            "config": self.cfg.as_dict(),
            "environment": {
                "python": platform.python_version(),
                "platform": platform.platform(),
                "goat_framework": _framework_version(),
            },
        }
        (out_dir / "run_manifest.json").write_text(
            json.dumps(manifest, indent=2, default=str), encoding="utf-8",
        )

    # ------------------------------------------------------------------ #
    def _save_snapshots(self, snap_dir: Path, merged: list[dict]) -> dict:
        snap_dir.mkdir(parents=True, exist_ok=True)
        paths: dict[str, str] = {}
        for g in merged:
            snap = g.get("best_snapshot")
            if snap is None:
                continue
            _conf, _frame, crop = snap
            fname = f"goat_{_safe_filename(g['goat_id'])}.jpg"
            cv2.imwrite(str(snap_dir / fname), crop)
            paths[g["goat_id"]] = f"{self.cfg.snapshot_dir}/{fname}"
        return paths

    # ------------------------------------------------------------------ #
    def _write_csv(self, path: Path, merged: list[dict], snap_paths: dict) -> dict:
        with open(path, "w", newline="", encoding="utf-8") as fp:
            w = csv.writer(fp)
            w.writerow([
                "goat_id", "final_number", "number_stability", "observations",
                "track_ids", "first_frame", "last_frame", "frames_seen", "snapshot",
            ])
            for row in merged:
                w.writerow([
                    row["goat_id"],
                    row["final_number"] or "",
                    f"{row['number_stability']:.2f}",
                    row.get("number_observations", 0),
                    ";".join(str(t) for t in row["track_ids"]),
                    row["first_frame"] if row["first_frame"] is not None else "",
                    row["last_frame"] if row["last_frame"] is not None else "",
                    row["frames_seen"],
                    snap_paths.get(row["goat_id"], ""),
                ])
        return {
            "goats_detected": len(merged),
            "goats_with_number": sum(1 for r in merged if r["final_number"]),
        }


# --------------------------------------------------------------------------- #
def _probe_video(path: str) -> Tuple[float, int, Tuple[int, int]]:
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return fps, n, (w, h)


def _framework_version() -> str:
    try:
        from . import __version__
        return __version__
    except Exception:
        return "?"
