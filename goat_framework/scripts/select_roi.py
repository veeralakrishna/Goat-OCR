"""Interactive tool to pick per-video body ROI (region containing the painted number).

Also writes a preview PNG so you can verify the box afterwards.

Examples:
    python -m goat_framework.scripts.select_roi --video video/Vid-1.mp4
    python -m goat_framework.scripts.select_roi --video video/           # folder
    python -m goat_framework.scripts.select_roi --video video/ --review  # show saved
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

from ..roi_settings import DEFAULT_SETTINGS_PATH, get_bbox, load_roi, save_roi

VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".m4v"}


def _iter_videos(path: Path):
    if path.is_file():
        yield path
        return
    for p in sorted(path.iterdir()):
        if p.suffix.lower() in VIDEO_EXTS:
            yield p


def _pick(frame, title: str, prompt: str):
    print(prompt)
    x, y, w, h = cv2.selectROI(title, frame, showCrosshair=True, fromCenter=False)
    cv2.destroyAllWindows()
    if w == 0 or h == 0:
        return None
    return int(x), int(y), int(x + w), int(y + h)


def _preview_path(settings_path: str, stem: str) -> Path:
    return Path(settings_path).with_suffix("").parent / f"roi_preview_{stem}.jpg"


def _write_preview(frame, roi, out: Path) -> None:
    x1, y1, x2, y2 = roi
    preview = frame.copy()
    cv2.rectangle(preview, (x1, y1), (x2, y2), (0, 255, 120), 3)
    cv2.putText(preview, "BODY ROI", (x1, max(20, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 120), 2, cv2.LINE_AA)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), preview)


def _read_frame(video: Path, frame_idx: int):
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        print(f"ERROR: cannot open {video}", file=sys.stderr)
        return None, None, None
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ok, frame = cap.read()
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    if not ok:
        print(f"ERROR: cannot read frame from {video}", file=sys.stderr)
        return None, None, None
    return frame, w, h


def _process(video: Path, frame_idx: int, settings_path: str,
             force: bool, review: bool) -> int:
    saved = get_bbox(load_roi(settings_path, video.stem), "body_roi")
    if saved is not None and not force and not review:
        print(f"[SKIP] {video.stem}: body ROI already set to {saved} "
              f"(use --force to redraw).")
        return 0

    frame, w, h = _read_frame(video, frame_idx)
    if frame is None:
        return 2

    if review and saved is not None:
        preview = _preview_path(settings_path, video.stem)
        _write_preview(frame, saved, preview)
        print(f"[REVIEW] {video.stem}: {saved} -> {preview}")
        return 0

    body = _pick(frame, f"{video.stem}: BODY ROI",
                 "Drag a box around the GOAT BODY area (containing the "
                 "painted number), then press ENTER (or C to skip).")
    if body is None:
        print(f"[SKIP] {video.name} — no body ROI drawn.")
        return 1

    save_roi(settings_path, video.stem, body_roi=body, video_size=(w, h))
    preview = _preview_path(settings_path, video.stem)
    _write_preview(frame, body, preview)
    print(f"[OK] {video.stem}: body={body} -> {settings_path}  (preview: {preview})")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True, help="Video file or folder.")
    ap.add_argument("--frame", type=int, default=0, help="Frame index to grab.")
    ap.add_argument("--settings", default=DEFAULT_SETTINGS_PATH,
                    help=f"Shared ROI settings JSON (default: {DEFAULT_SETTINGS_PATH}).")
    ap.add_argument("--force", action="store_true",
                    help="Redraw even if a body ROI is already saved.")
    ap.add_argument("--review", action="store_true",
                    help="Do not draw \u2014 just export a preview image of the "
                         "currently saved ROI for each video.")
    args = ap.parse_args()

    video_arg = Path(args.video)
    if not video_arg.exists():
        print(f"ERROR: {video_arg} not found", file=sys.stderr)
        return 2

    videos = list(_iter_videos(video_arg))
    if not videos:
        print(f"ERROR: no videos in {video_arg}", file=sys.stderr)
        return 2

    rc = 0
    for v in videos:
        rc = _process(v, args.frame, args.settings, args.force, args.review) or rc
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
