"""Excel (.xlsx) export with embedded snapshots.

Optional dep: ``openpyxl`` (pip install openpyxl).
"""

from __future__ import annotations

import logging
from pathlib import Path


log = logging.getLogger(__name__)


def write_goats_xlsx(
    xlsx_path: Path,
    goats: list[dict],
    video_name: str,
) -> Path | None:
    try:
        from openpyxl import Workbook
        from openpyxl.drawing.image import Image as XLImage
        from openpyxl.styles import Alignment, Font, PatternFill
    except ImportError:
        log.warning("openpyxl not installed — skipping Excel export "
                    "(pip install openpyxl)")
        return None

    wb = Workbook()
    ws = wb.active
    ws.title = "Goats"

    header = ["Snapshot", "Goat #", "Number stability",
              "First frame", "Last frame", "Frames seen", "Track IDs"]
    ws.append(header)
    for i, _ in enumerate(header, 1):
        c = ws.cell(row=1, column=i)
        c.font = Font(bold=True, color="FFFFFF")
        c.fill = PatternFill("solid", fgColor="1F6FEB")
        c.alignment = Alignment(horizontal="center", vertical="center")

    ws.column_dimensions["A"].width = 20
    for col in "BCDEFG":
        ws.column_dimensions[col].width = 16

    for row_idx, g in enumerate(goats, start=2):
        ws.row_dimensions[row_idx].height = 90
        ws.cell(row=row_idx, column=2, value=g.get("final_number") or "?")
        ws.cell(row=row_idx, column=3, value=f"{g.get('number_stability', 0):.0%}")
        ws.cell(row=row_idx, column=4, value=g.get("first_frame"))
        ws.cell(row=row_idx, column=5, value=g.get("last_frame"))
        ws.cell(row=row_idx, column=6, value=g.get("frames_seen"))
        ws.cell(row=row_idx, column=7, value=", ".join(str(t) for t in g.get("track_ids", [])))
        for col in range(2, 8):
            ws.cell(row=row_idx, column=col).alignment = Alignment(
                horizontal="center", vertical="center")

        snap = g.get("snapshot_path")
        if snap:
            snap_path = xlsx_path.parent / snap
            if snap_path.exists():
                try:
                    img = XLImage(str(snap_path))
                    img.width, img.height = 140, 100
                    ws.add_image(img, f"A{row_idx}")
                except Exception as exc:
                    log.debug("Could not embed snapshot %s: %s", snap_path, exc)

    ws3 = wb.create_sheet("Summary")
    ws3.append(["Video", video_name])
    ws3.append(["Goats detected", len(goats)])
    for r in range(1, 3):
        ws3.cell(row=r, column=1).font = Font(bold=True)
    ws3.column_dimensions["A"].width = 26
    ws3.column_dimensions["B"].width = 40

    wb.save(xlsx_path)
    return xlsx_path
