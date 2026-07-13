"""``python -m goat_framework <video>`` — quick one-shot detection."""

from __future__ import annotations

import argparse
import json
import sys

from .api import detect_number


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="goat_framework")
    p.add_argument("video", help="Path to input video")
    p.add_argument("--out", default=None, help="Output directory (default: temp dir)")
    p.add_argument("--roi", nargs=4, type=int, metavar=("X1", "Y1", "X2", "Y2"),
                   help="Optional body ROI covering the painted number")
    p.add_argument("--json", action="store_true", help="Print JSON instead of text")
    args = p.parse_args(argv)

    roi = tuple(args.roi) if args.roi else None
    result = detect_number(args.video, body_roi=roi, output_dir=args.out)

    if args.json:
        print(json.dumps(result.as_dict(), indent=2))
    else:
        if result.ok:
            print(f"Number: {result.number}   (confidence={result.confidence:.2f}, "
                  f"observations={result.observations})")
        else:
            cand = result.candidate or "?"
            print(f"No confident number. Best guess: {cand} "
                  f"(observations={result.observations})")
        print(f"Artefacts: {result.output_dir}")
    return 0 if result.ok else 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
