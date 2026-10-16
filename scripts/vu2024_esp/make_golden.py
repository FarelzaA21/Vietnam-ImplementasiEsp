"""Check the firmware's C frontend against Python and write the on-board self-test clips.

1. Builds `deploy/esp32/vu_gunshot_s3/main/vu_frontend.c` for the host with gcc and runs it on
   test_windows clips (every gunshot plus a random sample of noise). Its int8 features are
   compared with the features `export_tflite.py prepare` stored, quantised the way the C code
   does. Float rounding (FFT order, logf) may flip a few values by 1; anything larger is a bug.
2. Writes `main/golden.bin`: the PCM of a few test_windows clips, the int8 features Python
   expects for them and the int8 TFLite logit `export_tflite.py convert` scored. The firmware
   self-test streams that PCM through the same frontend and model at boot and prints both.

golden.bin layout (little-endian): "VUG1", u32 clip count, u32 samples per clip,
u32 features per clip; then per clip: char name[64], i32 label, f32 expected logit,
i16 pcm[samples], i8 features[features].

Usage (env game_sfx, after export_tflite.py convert):
    python scripts/vu2024_esp/make_golden.py
"""

from __future__ import annotations

import argparse
import csv
import re
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parents[2]
EXPORT_DIR = REPO_ROOT / "data" / "processed" / "vu2024_esp" / "export"
MODEL_DIR = REPO_ROOT / "deploy" / "esp32" / "vu_tiny_model"
FIRMWARE_DIR = REPO_ROOT / "deploy" / "esp32" / "vu_gunshot_s3"
GOLDEN_PATH = FIRMWARE_DIR / "main" / "golden.bin"
SPLIT = "test_windows"


def header_defines() -> dict[str, float]:
    text = (MODEL_DIR / "vu_tiny_frontend.h").read_text()
    return {k: float(v.rstrip("f")) for k, v in re.findall(r"#define VU_TINY_(\w+) (\S+)", text)}


def quantize(features: np.ndarray, scale: float, zero_point: int) -> np.ndarray:
    """Round half away from zero, as C `roundf` (MelSpecFrontend.quantize_int8)."""
    scaled = features.astype(np.float32) / np.float32(scale)
    rounded = np.where(scaled >= 0, np.floor(scaled + 0.5), np.ceil(scaled - 0.5))
    return np.clip(rounded + zero_point, -128, 127).astype(np.int8)


def load_pcm(path: str, samples: int) -> np.ndarray:
    audio, _ = sf.read(path, dtype="int16", always_2d=True)
    if audio.shape[1] != 1:
        raise ValueError(f"{path}: the firmware check expects mono clips")
    pcm = audio[:samples, 0]
    return np.pad(pcm, (0, samples - len(pcm)))


def build_cli(out_dir: Path) -> Path:
    exe = out_dir / "frontend_cli"
    subprocess.run(
        [
            "gcc", "-O2", "-std=c11", "-Wall", "-Wextra", "-Werror",
            f"-I{FIRMWARE_DIR / 'main'}", f"-I{MODEL_DIR}",
            str(FIRMWARE_DIR / "host" / "frontend_cli.c"),
            str(FIRMWARE_DIR / "main" / "vu_frontend.c"),
            str(MODEL_DIR / "vu_tiny_frontend.c"),
            "-lm", "-o", str(exe),
        ],
        check=True,
    )  # fmt: skip
    return exe


def c_features(exe: Path, pcm: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    out = subprocess.run([str(exe)], input=pcm.astype("<i2").tobytes(), capture_output=True, check=True).stdout
    return np.frombuffer(out, dtype=np.int8).reshape(shape)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--noise", type=int, default=300, help="noise clips in the parity check")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    d = header_defines()
    samples, shape = int(d["CONTEXT_SAMPLES"]), (int(d["NUM_FRAMES"]), int(d["N_MELS"]))
    data = np.load(EXPORT_DIR / f"{SPLIT}.npz")
    files, labels = data["files"], data["labels"]
    expected = quantize(data["features"], d["INPUT_SCALE"], int(d["INPUT_ZERO_POINT"]))
    with (EXPORT_DIR / "int8_scores.csv").open() as handle:
        int8_logit = {row["file"]: float(row["score"]) for row in csv.DictReader(handle) if row["split"] == SPLIT}

    rng = np.random.default_rng(args.seed)
    noise = np.flatnonzero(labels == 0)
    picked = np.concatenate([np.flatnonzero(labels == 1), rng.choice(noise, min(args.noise, len(noise)), False)])

    with tempfile.TemporaryDirectory() as tmp:
        exe = build_cli(Path(tmp))
        diffs = np.stack(
            [
                np.abs(c_features(exe, load_pcm(files[i], samples), shape).astype(int) - expected[i])
                for i in picked
            ]
        )
    off = diffs > 0
    print(
        f"C vs Python int8 features on {len(picked)} {SPLIT} clips: "
        f"{off.mean() * 100:.4f}% of values differ, max |diff| {diffs.max()}, "
        f"{int(off.any(axis=(1, 2)).sum())} clips with any difference"
    )
    if diffs.max() > 1:
        sys.exit("C frontend disagrees with Python by more than 1 LSB - fix vu_frontend.c before flashing")

    # Golden: the best-scored gunshot and the median-scored noise clip.
    scores = np.array([int8_logit[f] for f in files])
    gunshot = int(np.flatnonzero(labels == 1)[np.argmax(scores[labels == 1])])
    order = noise[np.argsort(scores[noise])]
    golden = [gunshot, int(order[len(order) // 2])]

    blob = bytearray(b"VUG1" + struct.pack("<III", len(golden), samples, shape[0] * shape[1]))
    for i in golden:
        name = Path(files[i]).name.encode()[:63]
        blob += struct.pack("<64sif", name, int(labels[i]), scores[i])
        blob += load_pcm(files[i], samples).astype("<i2").tobytes()
        blob += expected[i].tobytes()
        print(f"golden: {Path(files[i]).name} label={labels[i]} int8 logit={scores[i]:.3f}")
    GOLDEN_PATH.write_bytes(bytes(blob))
    print(f"wrote {GOLDEN_PATH.relative_to(REPO_ROOT)} ({len(blob) / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
