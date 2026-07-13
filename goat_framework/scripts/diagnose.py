"""OCR forensics — see EXACTLY what the body-number OCR sees.

For each sampled frame, dumps:
  <out>/<video>/f000123/
      00_frame.jpg              raw sampled frame
      10_body_full.jpg          crop passed to OCR
      11..N variants            each preprocessing variant OCR actually tries
      99_annot.jpg              annotated with the OCR result
      raw_ocr.txt               PaddleOCR & EasyOCR text + confidence, per variant

Plus <out>/<video>/report.txt with a per-frame summary and a best-of pick.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Iterable, Optional

import cv2
import numpy as np

from ..config import Config
from ..roi_settings import DEFAULT_SETTINGS_PATH, get_bbox, load_roi, save_roi
from ..ocr import (
    _extract_digits,
    _get_easy,
    _get_paddle,
    _iter_paddle_lines,
    _paddle_ocr_call,
    body_variants,
    configure_paddle_server,
    read_body_number,
)
from ..utils import draw_label


VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".m4v"}


def _iter_videos(path: Path) -> Iterable[Path]:
    if path.is_file():
        yield path
        return
    for p in sorted(path.iterdir()):
        if p.suffix.lower() in VIDEO_EXTS:
            yield p


def _sample_frame_indices(total: int, n: int) -> list[int]:
    if total <= 0:
        return list(range(n))
    if n >= total:
        return list(range(total))
    step = total / (n + 1)
    return [int(step * (i + 1)) for i in range(n)]


def _select_roi_interactively(frame: np.ndarray, title: str, prompt: str,
                              required: bool = False) -> Optional[tuple[int, int, int, int]]:
    print(prompt)
    x, y, w, h = cv2.selectROI(title, frame, showCrosshair=True, fromCenter=False)
    cv2.destroyAllWindows()
    if w == 0 or h == 0:
        if required:
            raise SystemExit("No ROI selected.")
        return None
    return int(x), int(y), int(x + w), int(y + h)


def _paddle_raw_dump(paddle, img) -> list[tuple[str, float]]:
    try:
        return _iter_paddle_lines(_paddle_ocr_call(paddle, img))
    except Exception as exc:
        return [(f"[paddle error: {exc}]", 0.0)]


def _easy_raw_dump(img, allowlist: str) -> list[tuple[str, float]]:
    try:
        easy = _get_easy().readtext(img, allowlist=allowlist)
    except Exception as exc:
        return [(f"[easy error: {exc}]", 0.0)]
    return [(str(t), float(c)) for _bbox, t, c in easy]


def _process_frame(
    video_stem: str,
    frame_idx: int,
    frame: np.ndarray,
    out_root: Path,
    cfg: Config,
    body_roi: Optional[tuple[int, int, int, int]] = None,
) -> tuple[str, Optional[str], float]:
    frame_dir = out_root / f"f{frame_idx:06d}"
    frame_dir.mkdir(parents=True, exist_ok=True)
    h, w = frame.shape[:2]

    cv2.imwrite(str(frame_dir / "00_frame.jpg"), frame)
    raw: list[str] = [f"=== frame {frame_idx} ({video_stem}) ==="]
    paddle = _get_paddle()

    if body_roi is not None:
        bx1, by1, bx2, by2 = body_roi
        body_frame = frame[by1:by2, bx1:bx2]
    else:
        body_frame = frame
    cv2.imwrite(str(frame_dir / "10_body_full.jpg"), body_frame)

    # Every preprocessing variant OCR would try in production.
    best_local = (None, 0.0, "")  # (digits, conf, source)
    for i, (name, var) in enumerate(body_variants(
            body_frame, cfg.body_ocr_rotations, cfg.body_ocr_paint_mask), start=1):
        cv2.imwrite(str(frame_dir / f"{10+i}_variant_{name}.jpg"), var)
        raw.append(f"  variant_{name}: shape={var.shape}")
        for t, c in _paddle_raw_dump(paddle, var):
            raw.append(f"      paddle -> {c:.2f}  {t!r}")
            digits = _extract_digits(t, cfg.body_ocr_max_digits)
            if digits and c > best_local[1]:
                best_local = (digits, c, f"paddle/{name}")
        for t, c in _easy_raw_dump(var, "0123456789"):
            raw.append(f"      easy   -> {c:.2f}  {t!r}")
            digits = _extract_digits(t, cfg.body_ocr_max_digits)
            if digits and c > best_local[1]:
                best_local = (digits, c, f"easy/{name}")

    # Also run the full production read_body_number for comparison.
    body_final = read_body_number(
        body_frame, min_conf=cfg.body_ocr_min_conf,
        max_digits=cfg.body_ocr_max_digits, rotations=cfg.body_ocr_rotations,
        use_paint_mask=cfg.body_ocr_paint_mask,
    )

    annot = frame.copy()
    if body_roi is not None:
        bx1, by1, bx2, by2 = body_roi
        cv2.rectangle(annot, (bx1, by1), (bx2, by2), (0, 255, 120), 3)
        draw_label(annot, "BODY ROI", (bx1, max(0, by1 - 8)), (0, 255, 120), 0.7)
    prod = (f"prod #{body_final.text} ({body_final.confidence:.2f})"
            if body_final else "prod # NONE")
    best_txt = (f"best-of #{best_local[0]} ({best_local[1]:.2f} via {best_local[2]})"
                if best_local[0] else "best-of # NONE")
    draw_label(annot, prod, (10, h - 44), (255, 255, 255), 0.7)
    draw_label(annot, best_txt, (10, h - 12), (120, 255, 200), 0.7)
    cv2.imwrite(str(frame_dir / "99_annot.jpg"), annot)

    (frame_dir / "raw_ocr.txt").write_text("\n".join(raw), encoding="utf-8")
    return f"frame {frame_idx:6d}: {prod:38s} | {best_txt}", best_local[0], best_local[1]


def _process_video(
    video: Path, out_root: Path, samples: int,
    manual_body_roi: bool, settings_path: str,
) -> None:
    out_dir = out_root / video.stem
    out_dir.mkdir(parents=True, exist_ok=True)
    saved_body = get_bbox(load_roi(settings_path, video.stem), "body_roi")

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        print(f"[SKIP] cannot open {video}")
        return
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    indices = _sample_frame_indices(total, samples)

    frames: list[tuple[int, np.ndarray]] = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, f = cap.read()
        if ok:
            frames.append((idx, f))
    cap.release()
    if not frames:
        print(f"[SKIP] no frames read from {video}")
        return

    mid = frames[len(frames) // 2][1]

    body_roi: Optional[tuple[int, int, int, int]] = None
    body_src = "none (whole frame)"
    if saved_body is not None and not manual_body_roi:
        body_roi = saved_body
        body_src = f"saved ({settings_path})"
    elif manual_body_roi:
        body_roi = _select_roi_interactively(
            mid, "Select BODY ROI",
            "Drag a box around the GOAT BODY area, then ENTER. "
            "Press ENTER without a box to skip.",
        )
        body_src = "user-drawn" if body_roi is not None else "skipped"
    if body_roi is not None:
        save_roi(settings_path, video.stem, body_roi=body_roi, video_size=(w, h))

    (out_dir / "roi.json").write_text(
        json.dumps({
            "body_roi": ({"x1": body_roi[0], "y1": body_roi[1],
                          "x2": body_roi[2], "y2": body_roi[3], "source": body_src}
                         if body_roi is not None else None),
            "video_size": [w, h],
            "settings_file": settings_path,
        }, indent=2),
        encoding="utf-8",
    )

    cfg = Config()
    lines = [
        f"Video: {video}",
        f"  size={w}x{h}  fps={fps:.2f}  total_frames={total}",
        f"  body ROI ({body_src}): {body_roi}",
        "",
    ]
    from collections import Counter
    votes: Counter = Counter()
    for idx, frame in frames:
        line, digits, conf = _process_frame(video.stem, idx, frame,
                                             out_dir, cfg, body_roi=body_roi)
        lines.append("  " + line)
        if digits:
            votes[digits] += max(1, int(conf * 10))

    if votes:
        winner, votes_won = votes.most_common(1)[0]
        total_v = sum(votes.values())
        lines.append("")
        lines.append(f"  Best-of across {len(frames)} sampled frames: #{winner} "
                     f"({votes_won}/{total_v} weighted votes)")
    else:
        lines.append("")
        lines.append("  Best-of: no digits found in any variant.")

    (out_dir / "report.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"\nForensic dump: {out_dir.resolve()}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True, help="Video file or folder.")
    ap.add_argument("--out", required=True, help="Diagnostic output folder.")
    ap.add_argument("--samples", type=int, default=4, help="Frames per video (default 4).")
    ap.add_argument("--manual-body-roi", action="store_true",
                    help="Draw a BODY ROI interactively for each video.")
    ap.add_argument("--roi-settings", default=DEFAULT_SETTINGS_PATH,
                    help=f"Shared per-video ROI JSON (default: {DEFAULT_SETTINGS_PATH}).")
    ap.add_argument("--fast-ocr", action="store_true",
                    help="Use mobile Paddle weights (faster init).")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    configure_paddle_server(not args.fast_ocr)

    video_arg = Path(args.video)
    if not video_arg.exists():
        raise SystemExit(f"Video path not found: {video_arg}")
    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)

    for v in _iter_videos(video_arg):
        _process_video(v, out_root, args.samples,
                       args.manual_body_roi, args.roi_settings)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
