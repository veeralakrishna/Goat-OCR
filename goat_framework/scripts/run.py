"""Main CLI: run the goat body-ID extraction pipeline.

Examples:
    # single video (auto-fetches body ROI from roi_settings.json if present)
    python -m goat_framework.scripts.run --video video/Vid-1.mp4 --out-dir outputs/vid1

    # all videos in a folder, 4 in parallel, skipping ones already processed
    python -m goat_framework.scripts.run --video video/ --out-dir outputs --jobs 4 --resume

    # one-shot ROI override without editing the settings file
    python -m goat_framework.scripts.run --video video/Vid-1.mp4 --out-dir outputs/vid1 `
        --body-roi 120 340 780 620
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Optional

from ..config import Config
from ..roi_settings import DEFAULT_SETTINGS_PATH, get_bbox, load_roi
from ..utils import BBox


VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".m4v"}


def _worker(cfg, video_path, out_dir, body_roi):
    """Top-level worker so ProcessPoolExecutor can pickle it."""
    from ..pipeline import GoatPipeline
    return GoatPipeline(cfg).run(video_path, out_dir, body_roi=body_roi)


def _iter_videos(path: Path):
    if path.is_file():
        yield path
        return
    for p in sorted(path.iterdir()):
        if p.suffix.lower() in VIDEO_EXTS:
            yield p


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True, help="Video file or directory.")
    ap.add_argument("--out-dir", required=True, help="Directory for outputs.")
    ap.add_argument("--roi-settings", default=DEFAULT_SETTINGS_PATH,
                    help=f"Shared per-video ROI settings JSON "
                         f"(default: {DEFAULT_SETTINGS_PATH}).")
    ap.add_argument("--body-roi", type=int, nargs=4, metavar=("X1", "Y1", "X2", "Y2"),
                    help="One-shot body ROI override (applied to ALL videos in this "
                         "run; ignores --roi-settings).")
    ap.add_argument("--resume", action="store_true",
                    help="Skip videos whose output goats.csv already exists.")
    ap.add_argument("--model", default=None, help="Override detector model weights.")
    ap.add_argument("--device", default=None, help="Torch device (e.g. cpu, 0).")
    ap.add_argument("--max-frames", type=int, default=None, help="Debug: limit frames.")
    ap.add_argument("--conf", type=float, default=None, help="Detection confidence threshold.")
    ap.add_argument("--multi-goat", action="store_true",
                    help="Disable single-goat mode; one record per unique body number.")
    ap.add_argument("--use-detector", action="store_true",
                    help="Force use of the detector (default: no_detector=True).")
    ap.add_argument("--backend", choices=["yolo", "yolo-world", "rtdetr"], default=None,
                    help="Detector backend when --use-detector is on.")
    ap.add_argument("--prompts", nargs="+", default=None,
                    help="Text prompts for the yolo-world backend "
                         "(requires --use-detector --backend yolo-world).")
    ap.add_argument("--fast-ocr", action="store_true",
                    help="Use PaddleOCR mobile weights (faster, less accurate).")
    ap.add_argument("--stride", type=int, default=None,
                    help="Process every Nth frame for speed (default 1 = all).")
    ap.add_argument("--min-observations", type=int, default=None,
                    help="Require at least this many independent OCR readings "
                         "before accepting a number (default: from config).")
    ap.add_argument("--min-stability", type=float, default=None,
                    help="Require at least this majority-vote share [0..1] "
                         "before accepting a number (default: from config).")
    ap.add_argument("--no-paint-mask", action="store_true",
                    help="Disable HSV paint-color OCR variants.")
    ap.add_argument("--ocr-debug", action="store_true",
                    help="Save every body-crop OCR attempt to <out>/ocr_debug/.")
    ap.add_argument("--config", default=None,
                    help="Load full Config from a YAML/JSON file.")
    ap.add_argument("--save-config", default=None,
                    help="Write the effective Config to this YAML/JSON file and exit.")
    ap.add_argument("--jobs", type=int, default=1,
                    help="Batch: process N videos in parallel processes (default 1).")
    ap.add_argument("-v", "--verbose", action="store_true")
    return ap


def _apply_cli_overrides(cfg: Config, args) -> None:
    if args.model:
        cfg.model = args.model
    if args.device is not None:
        cfg.device = args.device
    if args.max_frames is not None:
        cfg.max_frames = args.max_frames
    if args.conf is not None:
        cfg.detection_conf = args.conf
    if args.multi_goat:
        cfg.single_goat_mode = False
    if args.use_detector:
        cfg.no_detector = False
    if args.backend is not None:
        cfg.detector_backend = args.backend
        if args.model is None:
            cfg.model = {
                "yolo": "yolo11n.pt",
                "yolo-world": "yolov8s-worldv2.pt",
                "rtdetr": "rtdetr-l.pt",
            }[args.backend]
    if args.prompts:
        cfg.detector_prompts = tuple(args.prompts)
    if args.fast_ocr:
        cfg.paddle_server_model = False
    if args.stride is not None:
        cfg.frame_stride = max(1, args.stride)
    if args.min_observations is not None:
        cfg.number_min_observations = args.min_observations
    if args.min_stability is not None:
        cfg.number_min_stability = args.min_stability
    if args.no_paint_mask:
        cfg.body_ocr_paint_mask = False
    if args.ocr_debug:
        cfg.ocr_debug = True


def main() -> int:
    args = _build_parser().parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    cfg = Config.from_file(args.config) if args.config else Config()
    _apply_cli_overrides(cfg, args)

    if args.save_config:
        cfg.to_file(args.save_config)
        logging.info("Wrote config to %s", args.save_config)
        return 0

    video_arg = Path(args.video)
    if not video_arg.exists():
        raise SystemExit(f"Video path not found: {video_arg}")

    videos = list(_iter_videos(video_arg))
    if not videos:
        raise SystemExit(f"No videos found in {video_arg}")

    override_roi: Optional[BBox] = tuple(args.body_roi) if args.body_roi else None

    def _resolve(video: Path) -> Optional[BBox]:
        if override_roi is not None:
            return override_roi
        return get_bbox(load_roi(args.roi_settings, video.stem), "body_roi")

    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    tasks = [(v, out_root / v.stem if len(videos) > 1 else out_root) for v in videos]

    if args.resume:
        before = len(tasks)
        tasks = [t for t in tasks if not (t[1] / cfg.csv_filename).exists()]
        skipped = before - len(tasks)
        if skipped:
            logging.info("--resume: skipping %d already-processed video(s).", skipped)

    if not tasks:
        logging.info("Nothing to do.")
        return 0

    jobs = max(1, args.jobs)
    summaries: list = []
    if jobs > 1 and len(tasks) > 1:
        logging.info("Running %d videos with %d parallel workers", len(tasks), jobs)
        from concurrent.futures import ProcessPoolExecutor, as_completed
        with ProcessPoolExecutor(max_workers=jobs) as ex:
            futs = {ex.submit(_worker, cfg, str(v), str(sub), _resolve(v)): v
                    for v, sub in tasks}
            for fut in as_completed(futs):
                v = futs[fut]
                try:
                    summaries.append(fut.result())
                except Exception as exc:
                    logging.error("FAILED %s: %s", v, exc)
    else:
        from ..pipeline import GoatPipeline
        pipeline = GoatPipeline(cfg)
        for v, sub in tasks:
            bd = _resolve(v)
            logging.info("Processing %s -> %s (body_roi=%s)", v, sub, bd)
            try:
                summaries.append(pipeline.run(str(v), str(sub), body_roi=bd))
            except Exception as exc:
                logging.exception("FAILED %s: %s", v, exc)

    if len(summaries) > 1:
        _write_batch_summaries(out_root, summaries)
    return 0


def _write_batch_summaries(out_root: Path, summaries: list) -> None:
    import csv as _csv
    summary_path = out_root / "batch_summary.csv"
    with open(summary_path, "w", newline="", encoding="utf-8") as fp:
        w = _csv.DictWriter(
            fp,
            fieldnames=["video", "goats_detected", "goats_with_number", "out_dir"],
        )
        w.writeheader()
        for s in summaries:
            w.writerow({k: s.get(k) for k in w.fieldnames})
    logging.info("Batch summary: %s", summary_path)

    all_goats_path = out_root / "all_goats.csv"
    with open(all_goats_path, "w", newline="", encoding="utf-8") as fp:
        w = _csv.writer(fp)
        w.writerow([
            "video", "goat_id", "final_number", "candidate_number",
            "number_stability", "observations",
            "first_frame", "last_frame", "frames_seen", "snapshot",
        ])
        for s in summaries:
            for g in s.get("goats", []):
                w.writerow([
                    s["video"],
                    g.get("goat_id", ""),
                    g.get("final_number") or "",
                    g.get("candidate_number") or "",
                    f"{g.get('number_stability', 0):.2f}",
                    g.get("number_observations", 0),
                    g.get("first_frame", ""),
                    g.get("last_frame", ""),
                    g.get("frames_seen", 0),
                    g.get("snapshot", ""),
                ])
    logging.info("All-goats CSV: %s", all_goats_path)


if __name__ == "__main__":
    raise SystemExit(main())
