"""High-level, one-call API for embedding the GOAT framework in another app.

Typical usage from your main application:

    from goat_framework import detect_number

    result = detect_number("path/to/video.mp4")
    print(result.number, result.confidence)

Or, for finer control:

    from goat_framework import detect_number, Config
    cfg = Config(body_ocr_min_conf=0.4, number_min_observations=1)
    result = detect_number("video.mp4", config=cfg, body_roi=(120, 340, 640, 720))
"""

from __future__ import annotations

import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

from . import constants  # noqa: F401  (side-effect: paddle env vars)
from .config import Config


BBox = Tuple[int, int, int, int]


@dataclass
class DetectionResult:
    """Result of running :func:`detect_number` on a single video."""

    number: Optional[str]           # confirmed body number, or None
    confidence: float               # 0.0-1.0 stability score across observations
    candidate: Optional[str]        # best guess even when confidence gate fails
    observations: int               # how many OCR reads supported the answer
    frames_seen: int                # frames the goat appeared in
    video: str                      # source video filename
    output_dir: Optional[str]       # where full artefacts were written (if any)

    @property
    def ok(self) -> bool:
        """True when a number met the confidence gates."""
        return self.number is not None

    def as_dict(self) -> dict:
        return {
            "number": self.number,
            "confidence": round(self.confidence, 4),
            "candidate": self.candidate,
            "observations": self.observations,
            "frames_seen": self.frames_seen,
            "video": self.video,
            "output_dir": self.output_dir,
        }


def detect_number(
    video_path: str,
    *,
    config: Optional[Config] = None,
    body_roi: Optional[BBox] = None,
    output_dir: Optional[str] = None,
) -> DetectionResult:
    """Run the full pipeline on ``video_path`` and return the detected number.

    Parameters
    ----------
    video_path :
        Path to the input video (any format OpenCV can read).
    config :
        Optional :class:`Config`. If omitted, defaults are used
        (single-goat mode, no detector, paint-mask OCR enabled).
    body_roi :
        Optional ``(x1, y1, x2, y2)`` box locating the painted digits in the
        frame. Skips detection entirely when supplied.
    output_dir :
        Where to write annotated video, snapshots, CSV/JSON/HTML. When
        ``None`` a temp directory is used and reported in
        :attr:`DetectionResult.output_dir` (caller is responsible for cleanup).

    Returns
    -------
    DetectionResult
        Always returned — check :attr:`DetectionResult.ok` to see whether a
        confident reading was obtained.
    """
    from .pipeline import GoatPipeline  # heavy import kept lazy

    cfg = config or Config()
    # Force single-goat mode: this API returns ONE number.
    cfg.single_goat_mode = True

    video_path = str(video_path)
    if output_dir is None:
        out_dir = tempfile.mkdtemp(prefix="goat_run_")
    else:
        out_dir = str(output_dir)
        Path(out_dir).mkdir(parents=True, exist_ok=True)

    pipeline = GoatPipeline(cfg)
    summary = pipeline.run(video_path, out_dir, body_roi=body_roi)

    goats = summary.get("goats") if isinstance(summary, dict) else None
    if not goats:
        return DetectionResult(
            number=None, confidence=0.0, candidate=None,
            observations=0, frames_seen=0,
            video=Path(video_path).name, output_dir=out_dir,
        )

    g = goats[0]
    return DetectionResult(
        number=g.get("final_number"),
        confidence=float(g.get("number_stability") or 0.0),
        candidate=g.get("candidate_number") or g.get("final_number"),
        observations=int(g.get("number_observations") or 0),
        frames_seen=int(g.get("frames_seen") or 0),
        video=Path(video_path).name,
        output_dir=out_dir,
    )
