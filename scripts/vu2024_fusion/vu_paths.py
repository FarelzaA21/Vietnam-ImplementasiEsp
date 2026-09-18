"""Where the Vu et al. (2024) data lives and how its wavs map to its JPEGs.

The Zenodo wavs and the shipped JPEGs share a `<date>_<time>_<idx>_` core but differ in
prefix: training/validation clips carry the class (`gunshot_...`), while the sliding-window
test clips were cut before labelling and are named `_<date>_<time>_<idx>_.wav` against
`noise_<...>.jpg` / `gunshot_<...>.jpg`. Balanced-set JPEGs additionally carry ` copy N`.
"""

from __future__ import annotations

import re
from pathlib import Path

JPEG_ROOT = Path("/home/orlando/orlando/ReferenceCode/Vietnam-Gunshots/data")
CLIP_ROOT = Path("data/vu2024_clips")

_COPY = re.compile(r" copy( \d+)?$")
_PREFIX = re.compile(r"^(gunshot|noise)?_")


def match_key(stem: str) -> str:
    """`gunshot_20191120_190013_598_`, `_20191120_190013_598_` -> `20191120_190013_598_`."""
    return _PREFIX.sub("", _COPY.sub("", stem), count=1)


def clips_dir(name: str) -> Path:
    """Locate e.g. `testdatacombined_clips` under the extracted deposit, skipping __MACOSX."""
    for path in CLIP_ROOT.rglob(name):
        if path.is_dir() and "__MACOSX" not in path.parts:
            return path
    raise FileNotFoundError(f"{name} not found under {CLIP_ROOT}; run scripts/vu2024_fusion/download_zenodo.py")


def wav_jpeg_pairs(clips_name: str, split: str, jpeg_split_dir: Path) -> tuple[list[tuple[Path, Path, int]], list[Path]]:
    """(wav, jpg, label) for every wav in `<clips>/<split>/<class>/` with a shipped JPEG,
    plus the wavs that have none (the deposit holds a few clips the JPEG set dropped)."""
    root = clips_dir(clips_name)
    pairs, orphans = [], []
    for label, cls in ((1, "gunshot"), (0, "noise")):
        jpgs = {match_key(p.stem): p for p in (jpeg_split_dir / cls).glob("*.jpg")}
        for wav in sorted((root / split / cls).glob("*.wav")):
            jpg = jpgs.get(match_key(wav.stem))
            (pairs.append((wav, jpg, label)) if jpg is not None else orphans.append(wav))
    return pairs, orphans
