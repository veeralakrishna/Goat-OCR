"""Shared per-video ROI settings — body region containing the painted number.

A single JSON file keyed by video stem so the interactive setup step
(diagnose.py / select_roi.py) can persist the box that the main pipeline
auto-loads on every subsequent run.

File layout::

    {
      "Vid-1": {
        "body_roi":   [x1, y1, x2, y2],
        "video_size": [w, h]
      },
      ...
    }
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional, Tuple

BBox = Tuple[int, int, int, int]

DEFAULT_SETTINGS_PATH = "roi_settings.json"


def _read(path: str | Path) -> dict:
    p = Path(path)
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text(encoding="utf-8")) or {}
    except json.JSONDecodeError:
        return {}


def load_roi(path: str | Path, stem: str) -> dict:
    """Return the settings block for one video (empty dict if none)."""
    data = _read(path)
    entry = data.get(stem, {})
    return entry if isinstance(entry, dict) else {}


def get_bbox(entry: dict, key: str = "body_roi") -> Optional[BBox]:
    val = entry.get(key)
    if not val or len(val) != 4:
        return None
    return int(val[0]), int(val[1]), int(val[2]), int(val[3])


def save_roi(
    path: str | Path,
    stem: str,
    *,
    body_roi: Optional[BBox] = None,
    video_size: Optional[Tuple[int, int]] = None,
) -> None:
    """Merge-and-write ROI settings for one video."""
    p = Path(path)
    data = _read(p)
    entry = data.get(stem, {}) if isinstance(data.get(stem), dict) else {}
    if body_roi is not None:
        entry["body_roi"] = [int(v) for v in body_roi]
    if video_size is not None:
        entry["video_size"] = [int(video_size[0]), int(video_size[1])]
    data[stem] = entry
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, indent=2), encoding="utf-8")
