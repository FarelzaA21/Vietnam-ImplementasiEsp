"""Extract the 72 acoustic descriptors for a list of audio files, once, with a keyed cache.

The cache key covers the file list (path, size, mtime), the sample rate and clip length,
and a hash of the extractor's own source, so editing `acoustic_descriptors.py` or swapping
a file invalidates it automatically. Extraction runs in spawned worker processes with one
BLAS thread each - the parent is usually a torch process, and forking that deadlocks.

This module must not import anything from `src.data`.
"""

from __future__ import annotations

import hashlib
import json
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Callable, Iterable, Sequence, TypeVar

import numpy as np

from src.features import acoustic_descriptors
from src.features.acoustic_descriptors import FEATURE_ORDER, compute_feature_vector

CACHE_FORMAT_VERSION = 1  # bump when load_clip changes
T = TypeVar("T")
R = TypeVar("R")


def extractor_source_hash() -> str:
    return hashlib.sha1(Path(acoustic_descriptors.__file__).read_bytes()).hexdigest()[:12]


def make_key(paths: Sequence[Path], sample_rate: int, clip_seconds: float, window: str = "center") -> str:
    payload = {
        "format": CACHE_FORMAT_VERSION,
        "extractor": extractor_source_hash(),
        "feature_order": FEATURE_ORDER,
        "sample_rate": sample_rate,
        "clip_seconds": clip_seconds,
        "window": window,
        "files": [[str(p), p.stat().st_size, p.stat().st_mtime_ns] for p in paths],
    }
    return hashlib.sha1(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]


def load_clip(
    path: str | Path, sample_rate: int, clip_seconds: float, pad: bool = True, window: str = "center"
) -> np.ndarray:
    """Mono float32 at `sample_rate`, cropped to at most `clip_seconds`.

    `window="center"` takes the middle of the clip; `"peak"` centres the window on the
    envelope maximum (10 ms RMS), which is what makes a fixed-length, duration-blind
    protocol possible on corpora whose clip lengths correlate with the label.

    `pad=True` zero-pads shorter clips up to `clip_seconds`. Rendering passes `pad=False`:
    seewave's row-median noise reduction is computed across time, so padded silence would
    drag every row's median to the floor. Callers that need duration blindness must drop
    clips shorter than `clip_seconds` instead of padding them.
    """
    import librosa  # imported here so spawned workers pay the cost, not the parent

    y, _ = librosa.load(str(path), sr=sample_rate, mono=True)  # default soxr_hq resampler
    target = int(round(sample_rate * clip_seconds))
    if y.shape[0] > target:
        if window == "peak":
            hop = max(1, sample_rate // 100)
            env = np.sqrt(np.convolve(y.astype(np.float64) ** 2, np.ones(hop) / hop, mode="same"))
            centre = int(np.argmax(env))
            start = int(np.clip(centre - target // 2, 0, y.shape[0] - target))
        else:
            start = (y.shape[0] - target) // 2
        y = y[start : start + target]
    elif pad and y.shape[0] < target:
        y = np.pad(y, (0, target - y.shape[0]))
    return y.astype(np.float32)


def load_and_extract(args: tuple[str, int, float, str]) -> np.ndarray:
    path, sample_rate, clip_seconds, window = args
    return compute_feature_vector(load_clip(path, sample_rate, clip_seconds, window=window), sr=sample_rate)


def _worker_init() -> None:
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[var] = "1"
    try:
        import torch

        torch.set_num_threads(1)
    except ImportError:
        pass


def parallel_map(fn: Callable[[T], R], items: Sequence[T], num_workers: int | None, desc: str = "") -> list[R]:
    num_workers = num_workers or os.cpu_count() or 1
    try:
        from tqdm import tqdm
    except ImportError:  # pragma: no cover
        tqdm = lambda it, **_: it  # noqa: E731

    if num_workers <= 1:
        return [fn(item) for item in tqdm(items, desc=desc, total=len(items))]

    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=num_workers, mp_context=context, initializer=_worker_init) as pool:
        return list(tqdm(pool.map(fn, items, chunksize=8), desc=desc, total=len(items)))


def extract_descriptors(
    paths: Iterable[str | Path],
    cache_path: str | Path | None,
    sample_rate: int = 16_000,
    clip_seconds: float = 4.0,
    num_workers: int | None = None,
    window: str = "center",
) -> np.ndarray:
    """Return a float32 [N, 72] array for `paths`, from cache when the key matches."""
    paths = [Path(p) for p in paths]
    key = make_key(paths, sample_rate, clip_seconds, window)
    cache_path = Path(cache_path) if cache_path is not None else None

    if cache_path is not None and cache_path.exists():
        with np.load(cache_path, allow_pickle=False) as bundle:
            if str(bundle["key"]) == key and bundle["features"].shape == (len(paths), len(FEATURE_ORDER)):
                print(f"descriptor cache hit: {cache_path} ({len(paths)} clips)")
                return bundle["features"]
        print(f"descriptor cache stale (key changed): rebuilding {cache_path}")

    started = time.time()
    rows = parallel_map(
        load_and_extract,
        [(str(p), sample_rate, clip_seconds, window) for p in paths],
        num_workers,
        desc="descriptors",
    )
    features = np.stack(rows).astype(np.float32)

    bad = np.where(~np.isfinite(features).all(axis=1))[0]
    if bad.size:
        raise RuntimeError(f"non-finite descriptors for {bad.size} clips, e.g. {[str(paths[i]) for i in bad[:5]]}")
    silent = np.where((features == 0).all(axis=1))[0]
    if silent.size:
        print(f"warning: {silent.size} silent clip(s) produced the zero vector, e.g. {[paths[i].name for i in silent[:5]]}")
    print(f"extracted {len(paths)} clips in {time.time() - started:.0f} s")

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache_path.with_name(f"{cache_path.name}.tmp-{os.getpid()}")
        with tmp.open("wb") as handle:  # a file handle keeps np.savez from appending ".npz"
            np.savez(
                handle,
                key=np.array(key),
                features=features,
                paths=np.array([str(p) for p in paths]),
                feature_order=np.array(FEATURE_ORDER),
            )
        os.replace(tmp, cache_path)
        cache_path.with_suffix(".json").write_text(
            json.dumps(
                {
                    "key": key,
                    "extractor": extractor_source_hash(),
                    "sample_rate": sample_rate,
                    "clip_seconds": clip_seconds,
                    "window": window,
                    "n_clips": len(paths),
                    "n_silent": int(silent.size),
                    "silent": [str(paths[i]) for i in silent],
                    "written": time.strftime("%Y-%m-%d %H:%M:%S"),
                },
                indent=2,
            )
        )
    return features
