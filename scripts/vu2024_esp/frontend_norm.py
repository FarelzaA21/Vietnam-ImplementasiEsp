"""Scalar mean/std of the train-split log-mel values, for `configs/data/vu2024_audio.yaml`.

The frontend normalises with one global (mean, std) pair so the device needs two constants,
not a per-band table. Run after changing any frontend parameter and paste the result into
`frontend.norm_mean` / `frontend.norm_std`.

Usage:
    python scripts/vu2024_esp/frontend_norm.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from src.data.components.vu2024_audio_dataset import load_manifest_features  # noqa: E402

DATA_YAML = REPO_ROOT / "configs" / "data" / "vu2024_audio.yaml"
TRAIN_MANIFEST = REPO_ROOT / "data" / "processed" / "vu2024_esp" / "manifests" / "train.csv"


def main() -> None:
    frontend = yaml.safe_load(DATA_YAML.read_text())["frontend"]
    frontend.update(norm_mean=0.0, norm_std=1.0)
    features = load_manifest_features(str(TRAIN_MANIFEST), frontend)
    print(f"{len(features)} train clips, shape {tuple(features.shape[1:])}")
    print(f"norm_mean: {features.mean().item():.6f}")
    print(f"norm_std: {features.std().item():.6f}")


if __name__ == "__main__":
    main()
