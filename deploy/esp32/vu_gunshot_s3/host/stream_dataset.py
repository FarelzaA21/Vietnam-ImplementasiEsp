"""Score wav files from the PC on the ESP32-S3 (firmware built with CONFIG_VU_PC_STREAM).

Each window is 6 s of 16 kHz mono s16 PCM, prepared like the training clips
(src/data/components/vu2024_audio_dataset.py: mono mean, first 6 s, zero-padded). The log-mel
frontend and the int8 model run on the ESP32; this script only sends PCM and reads the logit.

    pip install numpy pyserial soundfile scipy
    python host/stream_dataset.py --port COM12 path/to/dataset --csv results.csv

Labels are optional: a file whose parent folder is named in --positive-dirs counts as a gunshot,
one in --negative-dirs as noise, and the script then prints a confusion matrix.
"""

import argparse
import csv
import sys
import time
from math import gcd
from pathlib import Path

import numpy as np
import serial
import soundfile as sf

SAMPLE_RATE = 16000
WINDOW_SAMPLES = 96000  # VU_TINY_CONTEXT_SAMPLES
HOP = 256
BLOCK_HOPS = 25  # kStreamBlockHops in main.cc
BLOCK_BYTES = BLOCK_HOPS * HOP * 2
AUDIO_EXTS = {".wav", ".flac", ".ogg"}


_resample_noted: set[int] = set()


def load_mono_16k(path: Path) -> np.ndarray:
    """Mono float32 in [-1, 1] at 16 kHz."""
    audio, rate = sf.read(path, dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    if rate != SAMPLE_RATE:
        from scipy.signal import resample_poly

        g = gcd(rate, SAMPLE_RATE)
        audio = resample_poly(audio, SAMPLE_RATE // g, rate // g).astype(np.float32)
        if rate not in _resample_noted:
            _resample_noted.add(rate)
            print(f"  note: {rate} Hz files are resampled to {SAMPLE_RATE} Hz (training clips were 16 kHz)")
    return audio


def windows(audio: np.ndarray, all_windows: bool) -> list[np.ndarray]:
    """6 s windows as s16; only the first one unless all_windows (consecutive, last one padded)."""
    count = max(1, -(-len(audio) // WINDOW_SAMPLES)) if all_windows else 1
    out = []
    for k in range(count):
        w = audio[k * WINDOW_SAMPLES : (k + 1) * WINDOW_SAMPLES]
        w = np.pad(w, (0, WINDOW_SAMPLES - len(w)))
        out.append(np.clip(np.round(w * 32768.0), -32768, 32767).astype("<i2"))
    return out


class Esp:
    def __init__(self, port: str, baud: int):
        self.ser = serial.Serial()
        self.ser.port, self.ser.baudrate, self.ser.timeout = port, baud, 0.2
        self.ser.dtr = self.ser.rts = False  # do not reset the board when the port opens
        self.ser.open()
        self.ser.reset_input_buffer()

    def line(self, timeout: float) -> str | None:
        """Next "VUR ..." line; other log lines are echoed."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            raw = self.ser.readline()
            if not raw:
                continue
            text = raw.decode("utf-8", "replace").strip()
            if text.startswith("VUR "):
                return text[4:]
            if text:
                print(f"  [esp] {text}")
        return None

    def expect(self, word: str, timeout: float) -> str:
        reply = self.line(timeout)
        if reply is None or not reply.startswith(word):
            raise RuntimeError(f"expected VUR {word}, got {reply!r}")
        return reply

    def score(self, pcm: np.ndarray) -> dict:
        for attempt in range(5):
            self.ser.write(b"VUW1")
            try:
                self.expect("READY", 4.0)  # > the firmware's 3 s timeout, so a stale window clears
                break
            except RuntimeError:
                if attempt == 4:
                    raise RuntimeError("no VUR READY: is the firmware built with CONFIG_VU_PC_STREAM, "
                                       "is the monitor closed and the baud rate right?")
        data = pcm.tobytes()
        for off in range(0, len(data), BLOCK_BYTES):
            self.ser.write(data[off : off + BLOCK_BYTES])
            self.expect("ACK", 5.0)
        result = self.expect("RESULT", 5.0)
        return {k: float(v) for k, v in (kv.split("=") for kv in result.split()[1:])}


def label_of(path: Path, root: Path, positive: set[str], negative: set[str]) -> int | None:
    """1/0 from the nearest folder below root named in positive/negative; "*" in negative means
    every other file. Folders above root (e.g. a "Gunshot" project folder) are ignored."""
    for part in reversed(path.parent.relative_to(root).parts):
        if part.lower() in positive:
            return 1
        if part.lower() in negative:
            return 0
    return 0 if "*" in negative else None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", type=Path, help="audio files or folders (searched recursively)")
    ap.add_argument("--port", required=True, help="the UART port of the board, e.g. COM12")
    ap.add_argument("--baud", type=int, default=921600, help="CONFIG_ESP_CONSOLE_UART_BAUDRATE")
    ap.add_argument("--all-windows", action="store_true",
                    help="score every consecutive 6 s window of long recordings, not only the first")
    ap.add_argument("--csv", type=Path, help="write one row per window")
    ap.add_argument("--resume", action="store_true",
                    help="keep the rows already in --csv, skip those files and append the rest")
    ap.add_argument("--positive-dirs", default="gunshot,gunshots,gun_shot,positive,1")
    ap.add_argument("--negative-dirs", default="noise,negative,background,0",
                    help='"*" labels every file outside the positive folders as noise')
    ap.add_argument("--wait-boot", type=float, default=0.0,
                    help="seconds to wait for the self-test to finish if the board was just reset")
    args = ap.parse_args()

    files = []
    for p in args.inputs:
        if p.is_dir():
            files += [(f, p) for f in sorted(p.rglob("*")) if f.suffix.lower() in AUDIO_EXTS]
        elif p.is_file():
            files.append((p, None))  # a single file is scored without a label
        else:
            sys.exit(f"not found: {p}")
    if not files:
        sys.exit("no audio files found")
    positive = {s.strip().lower() for s in args.positive_dirs.split(",")}
    negative = {s.strip().lower() for s in args.negative_dirs.split(",")}

    esp = Esp(args.port, args.baud)
    if args.wait_boot:
        esp.line(args.wait_boot)
    # Rows are written as they come, so an interrupted run keeps what it has scored; --resume
    # reloads them, skips those files and appends the rest.
    rows, done = [], set()
    if args.resume and args.csv and args.csv.exists():
        with args.csv.open(newline="") as f:
            for row in csv.DictReader(f):
                if row.get("model_ms") in (None, ""):
                    continue  # a row cut short when the run was killed
                for key in ("window", "gunshot"):
                    row[key] = int(float(row[key]))
                row["label"] = "" if row["label"] == "" else int(row["label"])
                for key in ("start_s", "logit", "p", "frontend_ms", "model_ms"):
                    row[key] = float(row[key])
                rows.append(row)
                done.add(row["file"])
        files = [(p, r) for p, r in files if str(p) not in done]
        print(f"resume: {len(done)} file(s) already in {args.csv}, {len(files)} to go")
    if args.csv and rows:
        with args.csv.open("w", newline="") as f:  # rewrite without any cut-short last row
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    csv_file = args.csv.open("a" if rows else "w", newline="") if args.csv else None
    writer = csv.DictWriter(csv_file, fieldnames=list(rows[0].keys())) if rows else None
    start = time.monotonic()
    print(f"{len(files)} file(s) -> ESP32 on {args.port} @ {args.baud}")
    for i, (path, root) in enumerate(files, 1):
        label = None if root is None else label_of(path, root, positive, negative)
        group = path.parent.relative_to(root).parts[0] if root is not None and path.parent != root else ""
        for k, pcm in enumerate(windows(load_mono_16k(path), args.all_windows)):
            r = esp.score(pcm)
            row = {"file": str(path), "group": group, "window": k, "start_s": k * WINDOW_SAMPLES / SAMPLE_RATE,
                   "label": "" if label is None else label, **r}
            rows.append(row)
            if csv_file:
                if writer is None:
                    writer = csv.DictWriter(csv_file, fieldnames=list(row.keys()))
                    writer.writeheader()
                writer.writerow(row)
                csv_file.flush()
            verdict = "GUNSHOT" if r["gunshot"] else "noise"
            mark = "" if label is None else ("  ok" if int(r["gunshot"]) == label else "  WRONG")
            print(f"[{i}/{len(files)}] {group + '/' if group else ''}{path.name} w{k}: logit={r['logit']:+.2f} "
                  f"p={r['p']:.3f} -> {verdict}{mark}  (frontend {r['frontend_ms']:.2f} ms/frame, "
                  f"model {r['model_ms']:.0f} ms)")
    if csv_file:
        csv_file.close()

    print(f"\n{len(rows)} window(s) in {time.monotonic() - start:.0f} s")
    summary = [f"inputs: {' '.join(str(p) for p in args.inputs)}", f"windows: {len(rows)}"]
    groups = sorted({r["group"] for r in rows if r["group"]})
    if len(groups) > 1:
        summary.append("detected as GUNSHOT per folder:")
        for g in groups:
            hits = [r["gunshot"] for r in rows if r["group"] == g]
            summary.append(f"  {g:<20s} {int(sum(hits)):5d}/{len(hits):<5d} ({100 * sum(hits) / len(hits):5.1f}%)")
    labelled = [r for r in rows if r["label"] != ""]
    if labelled:
        tp = sum(1 for r in labelled if r["label"] == 1 and r["gunshot"])
        fn = sum(1 for r in labelled if r["label"] == 1 and not r["gunshot"])
        fp = sum(1 for r in labelled if r["label"] == 0 and r["gunshot"])
        tn = sum(1 for r in labelled if r["label"] == 0 and not r["gunshot"])
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        spec = tn / (tn + fp) if tn + fp else 0.0
        summary += ["confusion (label rows x predicted cols):",
                    "             pred noise  pred gunshot",
                    f"  noise      {tn:10d}  {fp:12d}",
                    f"  gunshot    {fn:10d}  {tp:12d}",
                    f"accuracy {(tp + tn) / len(labelled):.3f}  balanced accuracy {(rec + spec) / 2:.3f}",
                    f"precision {prec:.3f}  recall {rec:.3f}  F1 {f1:.3f}"]
    print("\n".join(summary))
    if args.csv:
        summary_path = args.csv.with_name(args.csv.stem + "_summary.txt")
        summary_path.write_text("\n".join(summary) + "\n")
        print(f"wrote {args.csv} and {summary_path}")


if __name__ == "__main__":
    main()
