"""Manifests for the ESP32 student: one row per Vu wav, with the AlexNet teacher's logit.

The teacher scores the shipped JPEG that belongs to each wav (the pairing and the
contaminated-test-clip rule come from `scripts/vu2024_fusion/build_manifests.py`), so the
student can be distilled from the paper model while it reads the wav itself.

Columns: file, label, group (source recording), split, teacher_logit.

Usage:
    python scripts/vu2024_esp/build_manifests.py \
        --ckpt logs/vu2024_repro/runs/2026-09-14_12-57-55/checkpoints/epoch_001.ckpt
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts" / "vu2024_fusion"))
from build_manifests import vu_rows  # noqa: E402
from score_cnn import load_backbone, score_images  # noqa: E402
from vu_paths import JPEG_ROOT  # noqa: E402

OUT_DIR = REPO_ROOT / "data" / "processed" / "vu2024_esp" / "manifests"
FIELDS = ["file", "label", "group", "split", "teacher_logit"]

# name -> (clips release, split inside it, shipped JPEG dir)
SPLITS = {
    "train": ("imagesvietnamunbalanced_clips", "train", JPEG_ROOT / "imagesvietnamunbalanced" / "train"),
    "valid": ("imagesvietnamunbalanced_clips", "valid", JPEG_ROOT / "imagesvietnamunbalanced" / "valid"),
    # Held-out clips of the unbalanced release (19 gunshot / 129 noise).
    "test_clips": ("imagesvietnamunbalanced_clips", "test", JPEG_ROOT / "imagesvietnamunbalanced" / "test"),
    # The paper's sliding-window test: two 1-h recordings cut into 6 s windows.
    "test_windows": ("testdatacombined_clips", "test", JPEG_ROOT / "testdatacombined" / "test"),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", type=Path, required=True, help="vu2024_repro AlexNet checkpoint (the teacher)")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    net, resize_mode = load_backbone(args.ckpt, args.device)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, (clips_name, split, jpeg_dir) in SPLITS.items():
        rows = vu_rows(clips_name, split, jpeg_dir, corpus="vu_vietnam")
        logits = score_images(net, [row["image"] for row in rows], resize_mode, args.device)
        path = args.out_dir / f"{name}.csv"
        with path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=FIELDS)
            writer.writeheader()
            for row, logit in zip(rows, logits):
                writer.writerow(
                    {
                        "file": row["file"],
                        "label": row["label"],
                        "group": row["group"],
                        "split": name,
                        "teacher_logit": f"{float(logit):.6f}",
                    }
                )
        positives = sum(int(row["label"]) for row in rows)
        print(f"{path.name:18s} {len(rows):5d} rows ({positives} gunshot / {len(rows) - positives} noise)")


if __name__ == "__main__":
    main()
