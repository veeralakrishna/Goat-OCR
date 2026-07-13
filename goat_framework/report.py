"""Self-contained HTML report generator for a processed video."""

from __future__ import annotations

import html
from pathlib import Path


_CSS = """
body { font-family: -apple-system, Segoe UI, Roboto, sans-serif; background:#0f1419; color:#e6edf3; margin:0; padding:24px; }
h1 { margin-top:0; }
.meta { color:#8b949e; margin-bottom:24px; }
.grid { display:grid; grid-template-columns:repeat(auto-fill, minmax(240px, 1fr)); gap:16px; }
.card { background:#161b22; border:1px solid #30363d; border-radius:8px; padding:12px; }
.card img { width:100%; border-radius:4px; background:#000; }
.num { font-size:1.6em; font-weight:700; color:#58a6ff; }
.candidate { color:#d29922; font-weight:600; }
.small { color:#8b949e; font-size:.85em; margin-top:8px; }
.section { margin-top:32px; }
video { max-width:100%; border-radius:8px; margin-top:12px; }
"""


def _card(g: dict) -> str:
    snap_rel = g.get("snapshot_path")
    img_tag = (f'<img src="{html.escape(snap_rel)}" alt="goat"/>'
               if snap_rel else '<div class="small">no snapshot</div>')
    num = g.get("final_number")
    candidate = g.get("candidate_number")
    if num:
        head = f'<div class="num">#{html.escape(str(num))}</div>'
    elif candidate:
        head = (f'<div class="candidate">candidate #{html.escape(str(candidate))} '
                f'(below confidence gate)</div>')
    else:
        head = '<div class="candidate">#? — no reading</div>'
    return f"""
      <div class="card">
        {img_tag}
        {head}
        <div class="small">
          stability {g.get('number_stability', 0):.0%}
          &middot; observations {g.get('number_observations', 0)}<br/>
          frames {g.get('frames_seen', 0)}<br/>
          tracks: {', '.join(str(t) for t in g.get('track_ids', []))}
        </div>
      </div>
    """


def write_report(
    out_dir: Path,
    video_name: str,
    goats: list[dict],
    annotated_video: str,
) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cards = "".join(_card(g) for g in goats)
    named = sum(1 for g in goats if g.get("final_number"))

    doc = f"""<!doctype html>
<html><head><meta charset="utf-8"><title>GOAT report — {html.escape(video_name)}</title>
<style>{_CSS}</style></head><body>
<h1>GOAT report — {html.escape(video_name)}</h1>
<div class="meta">
  {len(goats)} goat(s) detected &middot; {named} with a confident number
</div>

<div class="grid">{cards or '<div class="small">No goats detected.</div>'}</div>

<div class="section">
  <h2>Annotated video</h2>
  <video controls preload="metadata"><source src="{html.escape(annotated_video)}" type="video/mp4"/></video>
</div>
</body></html>
"""
    out_path = out_dir / "index.html"
    out_path.write_text(doc, encoding="utf-8")
    return out_path
