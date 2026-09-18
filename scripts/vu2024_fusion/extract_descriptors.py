"""Extract the 72 acoustic descriptors for every wav in a manifest into a keyed cache.

All corpora are loaded at 16 kHz (the Vietnam recordings' native rate) so no descriptor
can encode "which corpus" through bandwidth alone.

Usage:
    python scripts/vu2024_fusion/extract_descriptors.py --manifest .../urbansound8k.csv \
        --out data/processed/vu2024_fusion/descriptors/urbansound8k.npz --workers 16
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from src.features.descriptor_cache import extract_descriptors

SAMPLE_RATE = 16_000
CLIP_SECONDS = 4.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--seconds", type=float, default=CLIP_SECONDS)
    parser.add_argument("--window", choices=("center", "peak"), default="center")
    args = parser.parse_args()

    with args.manifest.open() as handle:
        paths = [row["file"] for row in csv.DictReader(handle)]
    features = extract_descriptors(paths, args.out, SAMPLE_RATE, args.seconds, args.workers, window=args.window)
    print(f"{args.out}: {features.shape}")


if __name__ == "__main__":
    main()
