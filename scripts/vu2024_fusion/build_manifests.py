"""Write the per-corpus manifests the fusion pipeline joins on.

Columns: file (wav), corpus, label (1 gunshot / 0 not), class, group (provenance unit),
fold, image (JPEG the CNN scores - shipped for Vu, rendered for UrbanSound8K).

Usage:
    python scripts/vu2024_fusion/build_manifests.py
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vu_paths import JPEG_ROOT, match_key, wav_jpeg_pairs  # noqa: E402

URBAN_ROOT = Path("data/Urbansound8K")
OUT_DIR = Path("data/processed/vu2024_fusion/manifests")
RENDER_DIR = Path("data/processed/vu2024_fusion/render")

# One of the five shipped test positives is also a training image (same file, same
# recording); it cannot be scored honestly, so the test manifest leaves it out.
CONTAMINATED_TEST = {"gunshot_20191119_110040_1_"}

FIELDS = ["file", "corpus", "label", "class", "group", "fold", "image"]


def apply_variant(rows: list[dict], variant: str, min_seconds: float, corpus_dir: str) -> list[dict]:
    """Fixed-window protocol: images come from our renderer for every corpus (so the CNN sees
    the same crop the descriptors see) and clips shorter than the window are dropped."""
    import soundfile as sf

    kept = []
    for row in rows:
        info = sf.info(row["file"])
        if info.duration < min_seconds:
            continue
        row = dict(row)
        row["image"] = str((RENDER_DIR / f"{corpus_dir}_{variant}" / f"{Path(row['file']).stem}.jpg").resolve())
        kept.append(row)
    print(f"  {corpus_dir}: kept {len(kept)}/{len(rows)} clips >= {min_seconds}s")
    return kept


def write(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    pos = sum(int(r["label"]) for r in rows)
    print(f"{path.name:22s} {len(rows):5d} rows  ({pos} gunshot / {len(rows) - pos} not)")


def vu_rows(clips_name: str, split: str, jpeg_split_dir: Path, corpus: str) -> list[dict]:
    pairs, orphans = wav_jpeg_pairs(clips_name, split, jpeg_split_dir)
    if orphans:
        print(f"  {clips_name}/{split}: {len(orphans)} wav(s) without a shipped JPEG skipped: {[o.name for o in orphans[:4]]}")
    rows = []
    for wav, jpg, label in pairs:
        key = match_key(wav.stem)
        if split == "test" and jpg.stem in CONTAMINATED_TEST:
            print(f"  skipping contaminated test clip {jpg.stem}")
            continue
        parts = key.split("_")
        rows.append(
            {
                "file": str(wav.resolve()),
                "corpus": corpus,
                "label": label,
                "class": "gunshot" if label else "noise",
                "group": "_".join(parts[:2]),  # <date>_<time> = source recording
                "fold": split,
                "image": str(jpg),
            }
        )
    return rows


def urbansound_rows() -> list[dict]:
    rows = []
    with (URBAN_ROOT / "UrbanSound8K.csv").open() as handle:
        for rec in csv.DictReader(handle):
            wav = URBAN_ROOT / f"fold{rec['fold']}" / rec["slice_file_name"]
            if not wav.exists():
                raise FileNotFoundError(wav)
            rows.append(
                {
                    "file": str(wav.resolve()),
                    "corpus": "urbansound8k",
                    "label": int(rec["class"] == "gun_shot"),
                    "class": rec["class"],
                    "group": rec["fsID"],
                    "fold": rec["fold"],
                    "image": str((RENDER_DIR / "urbansound8k" / f"{wav.stem}.jpg").resolve()),
                }
            )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", default=None, help="e.g. p075: fixed 0.75 s peak-centred window; drops shorter clips")
    parser.add_argument("--min-seconds", type=float, default=0.75)
    args = parser.parse_args()
    unbalanced = JPEG_ROOT / "imagesvietnamunbalanced"
    corpora = {
        "vu_train": vu_rows("imagesvietnamunbalanced_clips", "train", unbalanced / "train", "vu_vietnam"),
        "vu_valid": vu_rows("imagesvietnamunbalanced_clips", "valid", unbalanced / "valid", "vu_vietnam"),
        "vu_test": vu_rows("testdatacombined_clips", "test", JPEG_ROOT / "testdatacombined" / "test", "vu_vietnam"),
        "urbansound8k": urbansound_rows(),
    }
    for name, rows in corpora.items():
        if args.variant:
            rows = apply_variant(rows, args.variant, args.min_seconds, name)
            write(rows, OUT_DIR / f"{name}_{args.variant}.csv")
        else:
            write(rows, OUT_DIR / f"{name}.csv")


if __name__ == "__main__":
    main()
