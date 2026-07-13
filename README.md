# GOAT — Goat ID Extraction Framework

Robust computer-vision pipeline that:

1. **Detects goats** in a video (optional — off by default; see below).
2. **Tracks** each goat across frames with **ByteTrack** so identities stay stable.
3. **Reads the number painted on the goat's body** using **PaddleOCR** (PP-OCRv4)
   with per-track majority voting for noise-robust final IDs.
4. Produces an **annotated MP4**, a **per-frame JSONL** log, a **per-goat CSV**,
   a **JSON summary**, an **Excel workbook** with embedded snapshots, and a
   self-contained **HTML report**.

> **Weight extraction has been removed.** This framework now focuses exclusively
> on extracting the goat ID painted on the body.

## Why these tools

| Concern | Choice | Why |
|---|---|---|
| Detection (open-vocab) | **YOLO-World v2** | Zero-shot detects any class from a text prompt — works out of the box for Sirohi, Boer, and other breeds that COCO doesn't cover. |
| Detection (transformer) | **RT-DETR** | Ultralytics' transformer detector — SOTA on many benchmarks. |
| Detection (classic) | Ultralytics **YOLO11** | Fast, permissive, first-class tracking. |
| Tracking | ByteTrack (built into Ultralytics) | Best-in-class MOT, handles occlusions, stable IDs. |
| OCR (natural scenes) | **PaddleOCR PP-OCRv4 server** | Larger recognizer weights than the mobile default — significantly more accurate on painted numbers. |
| OCR fallback | EasyOCR | Independent implementation for cross-validation. |
| Aggregation | Per-track majority vote | Removes single-frame OCR noise. |

## Accuracy techniques built in

- **Body ROI (drag once, auto-fetch forever)** — pick the region containing
  the painted number one time per video with an interactive drag box; the
  choice is saved to `roi_settings.json` and auto-loaded on every subsequent
  run.
- **Torso-focused body OCR** — when no manual body ROI is set, the crop is
  reduced to the central torso rectangle (`config.body_torso_x/y`) to cut out
  head/legs/pasture noise.
- **Rotation-augmented OCR** — each body crop is OCR'd at 0°, -12°, +12°;
  the highest-confidence digits win. Handles tilted / turning goats.
- **Confidence-weighted majority vote** per track — a single misread frame
  cannot corrupt the final number.
- **Track merging by shared number** — when the tracker briefly loses a goat
  and re-acquires it with a new `track_id`, both tracks collapse into one row
  (as long as the OCR'd numbers match).
- **Detector-less mode (default)** — best for exotic breeds like Sirohi
  where the COCO `sheep` class doesn't fire, or when the goat is only
  partially in frame. The whole frame is treated as the goat and OCR runs on
  it directly. Enable YOLO with `--use-detector` when you have a fine-tuned
  model.
- **Broader detection class set** — when the detector IS active, it accepts
  sheep, cow, horse, dog, cat, bird with a lower conf threshold (0.15).
- **Single-goat mode (default)** — each source video is assumed to contain
  exactly one animal. All ByteTrack IDs collapse into a **single row per
  video**. Use `--multi-goat` to disable.
- **Multi-goat deduplication** — even when a video contains several animals,
  the framework never emits duplicate rows:
  - tracks sharing the same OCR'd number merge into one row,
  - unnamed track fragments that overlap in time with a numbered goat are
    absorbed into that goat (OCR briefly failed on the same animal),
  - tiny unnamed leftovers below `dedup_min_unnamed_frames` are dropped.
- **Digit-confusion cleanup** — post-processes OCR text to correct common
  glyph mistakes (O↔0, l/I↔1, S↔5, B↔8, …) before extracting digits.
- **Best-crop snapshots** per goat saved for QA/audit.
- **HTML report** — self-contained visual dashboard per video.
- **Excel `.xlsx` export** — formatted `goats.xlsx` with embedded snapshot
  thumbnails (needs `openpyxl`).
- **YAML/JSON config files** — `--config goat.yaml` to load, `--save-config`
  to dump the effective config.
- **Parallel batch processing** — `--jobs N` runs N videos concurrently.

## Install

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

First run auto-downloads the detector weights (if `--use-detector`) and
PaddleOCR PP-OCRv4 weights.

## Embedding in another application

The framework ships a one-call API — give it a video, get back the number and
confidence. Use this from your main app, a Flask/FastAPI endpoint, a batch
job, etc.

```python
from goat_framework import detect_number

result = detect_number("K:/GenZAI/GOAT/video1.mp4")

print(result.number)        # e.g. "6"  or  None
print(result.confidence)    # 0.0-1.0 stability of the majority vote
print(result.candidate)     # best guess even when the confidence gate failed
print(result.observations)  # how many OCR reads agreed
print(result.frames_seen)   # frames the goat appeared in
print(result.ok)            # True  when a confident number was obtained

# Or dump everything at once:
result.as_dict()
```

### Tuning + optional ROI + persistent outputs

```python
from goat_framework import detect_number, Config

cfg = Config(
    body_ocr_min_conf=0.40,        # accept weaker per-frame reads
    number_min_observations=1,     # emit even after a single agreeing frame
)

result = detect_number(
    "video.mp4",
    config=cfg,
    body_roi=(120, 340, 640, 720), # skip detection, OCR only this box
    output_dir="runs/video1",      # keep annotated video / snapshots / csv
)

if result.ok:
    print(f"Goat #{result.number} (conf={result.confidence:.2f})")
else:
    print(f"No confident read. Best guess: {result.candidate}")
```

When `output_dir` is omitted a temp folder is used and its path is returned
in `result.output_dir` (the caller owns cleanup).

### Command-line shortcut

Every entry point above is also reachable as a module:

```powershell
python -m goat_framework path/to/video.mp4
python -m goat_framework path/to/video.mp4 --roi 120 340 640 720 --out runs/vid1
python -m goat_framework path/to/video.mp4 --json
```

### Constants / Paddle env-vars

Framework-wide runtime flags (including the PaddlePaddle 3.x stability
workarounds `FLAGS_use_mkldnn=0` and `FLAGS_enable_pir_in_executor=0`) live
in [goat_framework/constants.py](goat_framework/constants.py). Edit the
`PADDLE_ENV` dict there to change them — real shell env-vars still win, so
you can also override per-run without touching the file.

## CLI Usage

### 1. One-time setup — pick the body ROI per video

Drag a box around the goat body area (containing the painted number) once.
The pick is saved to `roi_settings.json` keyed by video stem and auto-loaded
by every subsequent run.

```powershell
# All videos in a folder
python -m goat_framework.scripts.select_roi --video video/

# Single video
python -m goat_framework.scripts.select_roi --video video/Vid-1.mp4
```

You can also draw the ROI inside the diagnostic tool (see below) with
`--manual-body-roi`.

### 2. (Optional) Diagnose OCR on a few frames

See exactly what the body-number OCR sees and what Paddle/Easy return —
useful when digits aren't being read correctly.

```powershell
python -m goat_framework.scripts.diagnose --video video/ --out diag --samples 6
# Drag body boxes at the same time:
python -m goat_framework.scripts.diagnose --video video/ --out diag --manual-body-roi
```

Per sampled frame you get `diag/<video>/f<idx>/`:

- `00_frame.jpg` — raw frame
- `20_body_full.jpg` — crop passed to OCR
- `21_body_preprocessed.jpg` — after CLAHE
- `99_annot.jpg` — annotated with the OCR result
- `raw_ocr.txt` — every PaddleOCR & EasyOCR line + confidence

### 3. Run the full pipeline

By default the pipeline runs in **detector-less mode** (each video contains
one goat) with body-number OCR restricted to the saved body ROI.

```powershell
# Single video — auto-fetches body ROI from roi_settings.json
python -m goat_framework.scripts.run --video video/Vid-1.mp4 --out-dir outputs/vid1

# All videos in a folder
python -m goat_framework.scripts.run --video video/ --out-dir outputs

# YOLO-World open-vocabulary detection
python -m goat_framework.scripts.run --video video/ --out-dir outputs `
    --use-detector --backend yolo-world --prompts goat "sirohi goat" livestock

# RT-DETR transformer detector
python -m goat_framework.scripts.run --video video/ --out-dir outputs `
    --use-detector --backend rtdetr --model rtdetr-x.pt

# Faster (mobile) OCR weights
python -m goat_framework.scripts.run --video video/ --out-dir outputs --fast-ocr

# Custom ROI settings file (default: roi_settings.json)
python -m goat_framework.scripts.run --video video/ --out-dir outputs `
    --roi-settings my_rois.json
```

Outputs (in each per-video folder):

- `annotated.mp4` — video with goat boxes, IDs, and detected number overlay
- `frames.jsonl` — one JSON per frame with all detections + per-goat number
  stability score
- `goats.csv` — one row per physical goat (tracks merged by shared body
  number) with `snapshot` column pointing at the best-crop JPG
- `goats.json` — machine-readable version of `goats.csv`
- `goats.xlsx` — formatted Excel workbook with embedded snapshot thumbnails
- `snapshots/goat_<N>.jpg` — best-confidence body crop per goat
- `index.html` — self-contained visual dashboard
- `run_manifest.json` — full config + ROI + environment for reproducibility

### Batch outputs (multiple videos)

When you point `--video` at a folder, the following extra files are written
at the root of `--out-dir`:

- `batch_summary.csv` — one row per video (counts)
- `all_goats.csv` — one row **per goat across every video**

### Config files & parallelism

```powershell
# Save defaults to a YAML config, tweak by hand, then reuse
python -m goat_framework.scripts.run --save-config goat.yaml
python -m goat_framework.scripts.run --config goat.yaml --video video/ --out-dir outputs

# Process 4 videos in parallel
python -m goat_framework.scripts.run --video video/ --out-dir outputs --jobs 4
```

### Speed / debugging flags

```powershell
# Process every 2nd frame (~2× speedup, still stable tracking)
python -m goat_framework.scripts.run --video video/ --out-dir outputs --stride 2

# Dump every body-crop OCR attempt for tuning
python -m goat_framework.scripts.run --video video/Vid-1.mp4 --out-dir outputs/vid1 --ocr-debug
```

## Configuration

See [goat_framework/config.py](goat_framework/config.py) for all knobs
(confidence thresholds, OCR min-confidence, torso crop ratios, rotation
angles, dedup thresholds, etc.).

## Extending to a fine-tuned goat model

For production accuracy, fine-tune YOLO11 on a labelled goat dataset and
pass `--use-detector --backend yolo --model path/to/goat.pt`. No other
code changes needed.

## Tests

```powershell
python -m pytest tests -q
```
