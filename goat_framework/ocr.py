"""OCR — extract the number painted on a goat's body.

Two engines:
- **PaddleOCR** (default) — best on curved / low-contrast painted text.
- **EasyOCR** — cross-check fallback.

Heavy imports are deferred until first use.
"""

from __future__ import annotations

# NB: importing `constants` first applies PaddlePaddle stability env-vars
# BEFORE any paddle module is touched. Do not move this below cv2/numpy.
from . import constants  # noqa: F401

import logging
import re
from dataclasses import dataclass
from typing import List, Optional, Sequence

import cv2
import numpy as np


log = logging.getLogger(__name__)


@dataclass
class OcrResult:
    text: str
    confidence: float


# --------------------------------------------------------------------------- #
# Engine singletons
# --------------------------------------------------------------------------- #
_paddle_ocr = None
_paddle_ocr_is_server = False
_easy_ocr = None
_paddle_call_style: Optional[str] = None  # "v2" (accepts cls=) or "v3" (no cls)


def _paddle_ocr_call(paddle, img):
    """Call PaddleOCR handling API differences between v2 and v3+."""
    global _paddle_call_style
    if _paddle_call_style == "v2":
        return paddle.ocr(img, cls=True)
    if _paddle_call_style == "v3":
        if hasattr(paddle, "predict"):
            return paddle.predict(img)
        return paddle.ocr(img)
    try:
        out = paddle.ocr(img, cls=True)
        _paddle_call_style = "v2"
        return out
    except TypeError:
        _paddle_call_style = "v3"
        if hasattr(paddle, "predict"):
            return paddle.predict(img)
        return paddle.ocr(img)


def configure_paddle_server(server: bool) -> None:
    """Force re-init of the Paddle engine on next call with server=on/off."""
    global _paddle_ocr, _paddle_ocr_is_server
    if _paddle_ocr is not None and _paddle_ocr_is_server != server:
        _paddle_ocr = None
    _paddle_ocr_is_server = server


def _get_paddle():
    global _paddle_ocr
    if _paddle_ocr is None:
        from paddleocr import PaddleOCR
        import inspect
        sig_params = set(inspect.signature(PaddleOCR.__init__).parameters)
        candidate = {"lang": "en"}
        if "use_angle_cls" in sig_params:
            candidate["use_angle_cls"] = True
        if "show_log" in sig_params:
            candidate["show_log"] = False
        if _paddle_ocr_is_server:
            if "ocr_version" in sig_params:
                candidate["ocr_version"] = "PP-OCRv4"
            if "det_limit_side_len" in sig_params:
                candidate["det_limit_side_len"] = 1536
        try:
            _paddle_ocr = PaddleOCR(**candidate)
        except (TypeError, ValueError):
            _paddle_ocr = PaddleOCR(lang="en")
    return _paddle_ocr


def _get_easy():
    global _easy_ocr
    if _easy_ocr is None:
        import easyocr
        _easy_ocr = easyocr.Reader(["en"], gpu=False, verbose=False)
    return _easy_ocr


# --------------------------------------------------------------------------- #
# Preprocessing
# --------------------------------------------------------------------------- #
def _upscale(crop: np.ndarray, target: int = 384) -> np.ndarray:
    if crop.size == 0:
        return crop
    h, w = crop.shape[:2]
    if max(h, w) >= target:
        return crop
    scale = target / max(h, w)
    return cv2.resize(crop, (int(w * scale), int(h * scale)),
                      interpolation=cv2.INTER_CUBIC)


def _clahe_lab(crop: np.ndarray) -> np.ndarray:
    """Boost L-channel contrast in LAB space (preserves colour)."""
    if crop.size == 0:
        return crop
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    l = clahe.apply(l)
    return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)


def _preprocess_body_crop(crop: np.ndarray) -> np.ndarray:
    """Default body preprocessing: upscale small crops + CLAHE in LAB."""
    return _clahe_lab(_upscale(crop))


def _paint_mask_variants(crop: np.ndarray) -> list[np.ndarray]:
    """Isolate saturated paint pixels (typical livestock marks are bright red/
    blue/green on white fur). Returns up to 3 BGR images:

    - saturation mask (any bright colour)
    - inverted saturation mask (dark on light — useful when Paddle expects
      dark text)
    - adaptive threshold on grayscale (works when paint is faded)
    """
    variants: list[np.ndarray] = []
    if crop.size == 0:
        return variants
    up = _upscale(crop)

    hsv = cv2.cvtColor(up, cv2.COLOR_BGR2HSV)
    _, s, v = cv2.split(hsv)
    # Saturated AND reasonably bright — typical for paint on light fur.
    mask = cv2.inRange(hsv, (0, 60, 40), (179, 255, 255))
    if mask.mean() > 2:  # only add if some paint-like pixels exist
        m3 = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
        variants.append(m3)
        variants.append(cv2.bitwise_not(m3))

    gray = cv2.cvtColor(up, cv2.COLOR_BGR2GRAY)
    ad = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV, 31, 10,
    )
    variants.append(cv2.cvtColor(ad, cv2.COLOR_GRAY2BGR))
    return variants


def torso_crop(
    goat_crop: np.ndarray,
    x_frac: tuple[float, float],
    y_frac: tuple[float, float],
) -> np.ndarray:
    if goat_crop is None or goat_crop.size == 0:
        return goat_crop
    h, w = goat_crop.shape[:2]
    x1 = int(w * x_frac[0]); x2 = int(w * x_frac[1])
    y1 = int(h * y_frac[0]); y2 = int(h * y_frac[1])
    if x2 <= x1 or y2 <= y1:
        return goat_crop
    return goat_crop[y1:y2, x1:x2]


def _rotate(img: np.ndarray, angle: int) -> np.ndarray:
    if angle == 0 or img.size == 0:
        return img
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    cos, sin = abs(M[0, 0]), abs(M[0, 1])
    new_w = int(h * sin + w * cos)
    new_h = int(h * cos + w * sin)
    M[0, 2] += new_w / 2 - w / 2
    M[1, 2] += new_h / 2 - h / 2
    return cv2.warpAffine(img, M, (new_w, new_h),
                          borderMode=cv2.BORDER_REPLICATE)


def body_variants(
    crop: np.ndarray,
    rotations: Sequence[int] = (0,),
    use_paint_mask: bool = True,
) -> list[tuple[str, np.ndarray]]:
    """All preprocessing variants OCR will try. Named for debugging."""
    out: list[tuple[str, np.ndarray]] = []
    if crop is None or crop.size == 0:
        return out
    clahe = _preprocess_body_crop(crop)
    for angle in rotations:
        out.append((f"clahe_r{angle}", _rotate(clahe, angle)))
    if use_paint_mask:
        for i, var in enumerate(_paint_mask_variants(crop)):
            out.append((f"paint_v{i}", var))
    return out


# --------------------------------------------------------------------------- #
# Body-number OCR
# --------------------------------------------------------------------------- #
def read_body_number(
    crop: np.ndarray,
    min_conf: float,
    max_digits: int,
    rotations: Sequence[int] = (0,),
    use_paint_mask: bool = True,
) -> Optional[OcrResult]:
    """Extract the numeric marking painted on a goat's body.

    Tries multiple preprocessing variants (CLAHE at each rotation, plus
    saturation/paint-mask variants) and keeps the highest-confidence digit
    reading. Falls back to EasyOCR when PaddleOCR produces nothing usable.
    """
    if crop is None or crop.size == 0:
        return None

    best: Optional[OcrResult] = None
    paddle = _get_paddle()

    for _name, img in body_variants(crop, rotations, use_paint_mask):
        try:
            result = _paddle_ocr_call(paddle, img)
        except Exception as exc:  # pragma: no cover
            log.debug("PaddleOCR body call failed: %s", exc)
            result = None
        for text, conf in _iter_paddle_lines(result):
            candidate = _extract_digits(text, max_digits=max_digits)
            if candidate is None or conf < min_conf:
                continue
            if best is None or conf > best.confidence:
                best = OcrResult(candidate, conf)

    if best is not None:
        return best

    # EasyOCR fallback on the CLAHE variant (one call only — it's slow).
    try:
        easy = _get_easy().readtext(_preprocess_body_crop(crop),
                                    allowlist="0123456789")
    except Exception as exc:  # pragma: no cover
        log.debug("EasyOCR body call failed: %s", exc)
        easy = []
    for _bbox, text, conf in easy:
        candidate = _extract_digits(text, max_digits=max_digits)
        if candidate is None or conf < min_conf:
            continue
        if best is None or conf > best.confidence:
            best = OcrResult(candidate, float(conf))
    return best


# --------------------------------------------------------------------------- #
# Internals
# --------------------------------------------------------------------------- #
def _iter_paddle_lines(result) -> List[tuple[str, float]]:
    """Normalise the several shapes PaddleOCR returns across versions."""
    lines: List[tuple[str, float]] = []
    if not result:
        return lines
    for page in result:
        if page is None:
            continue
        if isinstance(page, dict):
            texts = page.get("rec_texts") or page.get("texts") or []
            scores = page.get("rec_scores") or page.get("scores") or []
            for t, s in zip(texts, scores):
                try:
                    lines.append((str(t), float(s)))
                except (TypeError, ValueError):
                    continue
            continue
        for item in page:
            try:
                _box, (text, conf) = item
                lines.append((str(text), float(conf)))
            except (ValueError, TypeError):
                try:
                    lines.append((str(item.text), float(item.score)))
                except Exception:
                    continue
    return lines


_DIGIT_MAP = str.maketrans({
    "O": "0", "o": "0", "Q": "0", "D": "0",
    "l": "1", "I": "1", "|": "1",
    "Z": "2",
    "S": "5", "s": "5",
    "G": "6",
    "T": "7",
    "B": "8",
    "g": "9", "q": "9",
})


def _extract_digits(text: str, max_digits: int) -> Optional[str]:
    cleaned = text.translate(_DIGIT_MAP)
    matches = re.findall(r"\d+", cleaned)
    if not matches:
        return None
    matches.sort(key=len, reverse=True)
    best = matches[0]
    if not 1 <= len(best) <= max_digits:
        return None
    return best
