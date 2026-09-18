"""Render seewave-style spectrogram JPEGs for every wav in a manifest, in parallel.

Clips are loaded at 16 kHz mono and centre-cropped to at most 4 s but NOT padded (see
`load_clip`). Output paths come from the manifest's `image` column.

Usage:
    python scripts/vu2024_fusion/render_images.py --manifest .../urbansound8k.csv --workers 16
"""

from __future__ import annotations

import argparse
import csv
from functools import lru_cache
from pathlib import Path

from src.features.descriptor_cache import load_clip, parallel_map
from src.features.seewave_spectrogram import load_palette, render

SAMPLE_RATE = 16_000
MAX_SECONDS = 4.0

_palette = lru_cache(maxsize=1)(load_palette)  # one JSON read per worker process


def _render_one(args: tuple[str, str, float, str]) -> bool:
    wav, image, seconds, window = args
    if Path(image).exists():
        return False
    cfg = _palette()
    y = load_clip(wav, SAMPLE_RATE, seconds, pad=False, window=window)
    render(y, SAMPLE_RATE, cfg, image)
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--seconds", type=float, default=MAX_SECONDS)
    parser.add_argument("--window", choices=("center", "peak"), default="center")
    args = parser.parse_args()

    with args.manifest.open() as handle:
        rows = list(csv.DictReader(handle))
    jobs = [(row["file"], row["image"], args.seconds, args.window) for row in rows]
    done = parallel_map(_render_one, jobs, args.workers, desc="render")
    print(f"rendered {sum(done)} new images, {len(done) - sum(done)} already present -> {Path(rows[0]['image']).parent}")


if __name__ == "__main__":
    main()
