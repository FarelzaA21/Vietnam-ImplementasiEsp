"""Fetch the Vu et al. (2024) audio clips from Zenodo and check them against the shipped JPEGs.

Record 10.5281/zenodo.13893977 (CC-BY 4.0). `clipsforzenodo.zip` holds the .wav clips behind
three of the spectrogram folders - imagesvietnamunbalanced, imagesvietnam_belize and
testdatacombined - with the same basenames as the JPEGs. The Belize generalizability set is
not in this deposit.

Usage:
    python scripts/vu2024_fusion/download_zenodo.py [--out data/vu2024_clips] [--jpeg-root ...]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
import wave
import zipfile
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vu_paths import match_key  # noqa: E402

RECORD = "13893977"
FILENAME = "clipsforzenodo.zip"
API = f"https://zenodo.org/api/records/{RECORD}"
DEFAULT_JPEG_ROOT = Path("/home/orlando/orlando/ReferenceCode/Vietnam-Gunshots/data")

# Zenodo folder -> shipped JPEG folder. The fusion pipeline uses the first and last; the
# +Belize folder's 510 Katsis gunshots carry Freesound-style names with no JPEG counterpart.
REQUIRED = {"imagesvietnamunbalanced_clips", "testdatacombined_clips"}
CLIP_TO_JPEG = {
    "imagesvietnamunbalanced_clips": "imagesvietnamunbalanced",
    "imagesvietnam_belize_clips": "imagesvietnam_belize",
    "testdatacombined_clips": "testdatacombined",
}


def fetch_file_entry() -> dict:
    with urllib.request.urlopen(API, timeout=60) as response:
        record = json.load(response)
    for entry in record["files"]:
        if entry["key"] == FILENAME:
            return entry
    raise SystemExit(f"{FILENAME} not listed in record {RECORD}: {[f['key'] for f in record['files']]}")


def md5sum(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(url: str, target: Path, expected_size: int) -> None:
    if target.exists() and target.stat().st_size == expected_size:
        print(f"already downloaded: {target} ({expected_size / 1e6:.1f} MB)")
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(target.suffix + ".part")
    print(f"downloading {url} -> {target} ({expected_size / 1e6:.1f} MB)")
    with urllib.request.urlopen(url, timeout=120) as response, partial.open("wb") as handle:
        done = 0
        for chunk in iter(lambda: response.read(1 << 20), b""):
            handle.write(chunk)
            done += len(chunk)
            print(f"\r  {done / 1e6:8.1f} / {expected_size / 1e6:.1f} MB", end="", flush=True)
    print()
    partial.replace(target)


def extract(archive: Path, out_dir: Path) -> None:
    marker = out_dir / ".extracted"
    if marker.exists():
        print(f"already extracted under {out_dir}")
        return
    print(f"extracting {archive.name} ...")
    with zipfile.ZipFile(archive) as bundle:
        bundle.extractall(out_dir)
    marker.write_text(archive.name)


def wav_info(path: Path) -> tuple[int, int, float]:
    with wave.open(str(path), "rb") as handle:
        rate = handle.getframerate()
        return rate, handle.getnchannels(), handle.getnframes() / rate


def verify(out_dir: Path, jpeg_root: Path) -> bool:
    """Map wavs to shipped JPEGs and report audio format. True when the folders the fusion
    pipeline uses are >= 99% matched."""
    clip_dirs = [d for d in out_dir.rglob("*_clips") if d.is_dir() and "__MACOSX" not in d.parts]
    if not clip_dirs:
        print("no *_clips folders found after extraction; layout:")
        for p in sorted(out_dir.rglob("*"))[:20]:
            print("  ", p.relative_to(out_dir))
        return False

    total = matched = 0
    per_dir: dict[str, float] = {}
    rates: Counter = Counter()
    channels: Counter = Counter()
    durations: dict[str, Counter] = {}
    misses: list[str] = []

    for clip_dir in sorted(clip_dirs):
        jpeg_dir = jpeg_root / CLIP_TO_JPEG.get(clip_dir.name, "")
        wavs = sorted(clip_dir.rglob("*.wav")) + sorted(clip_dir.rglob("*.WAV"))
        jpeg_stems = {match_key(p.stem) for p in jpeg_dir.rglob("*.jpg")} if jpeg_dir.is_dir() else set()
        hit = 0
        for wav_path in wavs:
            total += 1
            if match_key(wav_path.stem) in jpeg_stems:
                matched += 1
                hit += 1
            else:
                misses.append(str(wav_path.relative_to(out_dir)))
            try:
                rate, nch, dur = wav_info(wav_path)
            except Exception as error:  # noqa: BLE001 - report and continue
                misses.append(f"{wav_path.relative_to(out_dir)} (unreadable: {error})")
                continue
            rates[rate] += 1
            channels[nch] += 1
            split = wav_path.parent.parent.name  # <clips>/<split>/<class>/<file>
            durations.setdefault(split, Counter())[round(dur)] += 1
        per_dir[clip_dir.name] = hit / len(wavs) if wavs else 0.0
        print(f"{clip_dir.name:32s} wavs={len(wavs):5d}  matched to JPEG={hit:5d}  ({jpeg_dir})")

    print(f"\nsample rates: {dict(rates)}   channels: {dict(channels)}")
    for split, counter in sorted(durations.items()):
        print(f"durations (s, rounded) in {split}: {dict(sorted(counter.items()))}")
    ratio = matched / total if total else 0.0
    print(f"\nbasename match: {matched}/{total} = {ratio:.1%}")
    if misses:
        print(f"unmatched ({len(misses)}), first 10:")
        for m in misses[:10]:
            print("  ", m)
    required_ok = all(per_dir.get(name, 0.0) >= 0.99 for name in REQUIRED)
    print(f"required folders {sorted(REQUIRED)} >= 99% matched: {required_ok}")
    return required_ok


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data/vu2024_clips"))
    parser.add_argument("--jpeg-root", type=Path, default=DEFAULT_JPEG_ROOT)
    parser.add_argument("--skip-download", action="store_true")
    args = parser.parse_args()

    archive = args.out / FILENAME
    if not args.skip_download:
        entry = fetch_file_entry()
        expected_md5 = entry["checksum"].split(":", 1)[-1]
        download(entry["links"]["self"], archive, entry["size"])
        actual = md5sum(archive)
        if actual != expected_md5:
            raise SystemExit(f"md5 mismatch: got {actual}, Zenodo says {expected_md5}")
        print(f"md5 OK: {actual}")
        extract(archive, args.out)

    ok = verify(args.out, args.jpeg_root)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
