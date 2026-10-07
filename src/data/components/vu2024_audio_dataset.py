from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import soundfile as sf
import torch
from torch.utils.data import Dataset

from src.data.components.melspec_frontend import MelSpecFrontend


class VuAudioDataset(Dataset):
    """Vu et al. (2024) wav clips as log-mel patches, with the teacher's logit per clip.

    Rows come from a manifest written by `scripts/vu2024_esp/build_manifests.py`
    (`file, label, group, split, teacher_logit`). Every clip is cropped or zero-padded to
    the frontend's context (6 s at 16 kHz by default) so the student sees exactly what the
    device buffers.

    Training-time augmentation is deliberately light (heavy augmentation hurt the earlier
    gunshot models): a random circular shift, so the event is not tied to one position in
    the window, and a random gain, so the log-mel level is not tied to one microphone.

    Items are `(features (1, frames, mels), label, teacher_logit)`; `teacher_logit` is NaN
    when the manifest has none.
    """

    def __init__(
        self,
        manifest: str,
        frontend: Dict,
        train: bool = False,
        gain_db: float = 6.0,
    ) -> None:
        self.frontend = MelSpecFrontend(**frontend)
        self.train = train
        self.gain_db = gain_db

        with Path(manifest).open() as handle:
            rows = list(csv.DictReader(handle))
        # (path, label) first so Vu2024LitModule._write_predictions can name each clip.
        self.samples: List[Tuple[Path, int, float]] = [
            (
                Path(row["file"]),
                int(row["label"]),
                float(row["teacher_logit"]) if row.get("teacher_logit") else math.nan,
            )
            for row in rows
        ]

    def __len__(self) -> int:
        return len(self.samples)

    @property
    def num_positive(self) -> int:
        return sum(label for _, label, _ in self.samples)

    @property
    def num_negative(self) -> int:
        return len(self.samples) - self.num_positive

    def load_waveform(self, path: Path) -> torch.Tensor:
        """Mono float32 in [-1, 1] at the frontend rate, cropped/padded to the context."""
        audio, rate = sf.read(path, dtype="float32", always_2d=True)
        if rate != self.frontend.sample_rate:
            raise ValueError(f"{path}: {rate} Hz, frontend expects {self.frontend.sample_rate} Hz")
        waveform = torch.from_numpy(audio.mean(axis=1))
        length = self.frontend.context_samples
        if waveform.numel() >= length:
            return waveform[:length]
        return torch.nn.functional.pad(waveform, (0, length - waveform.numel()))

    def augment(self, waveform: torch.Tensor) -> torch.Tensor:
        shift = int(torch.randint(0, waveform.numel(), (1,)))
        gain = 10.0 ** (float(torch.empty(1).uniform_(-self.gain_db, self.gain_db)) / 20.0)
        return torch.clamp(torch.roll(waveform, shift) * gain, -1.0, 1.0)

    def features(self, waveform: torch.Tensor) -> torch.Tensor:
        return self.frontend(waveform).unsqueeze(0)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        path, label, teacher_logit = self.samples[index]
        waveform = self.load_waveform(path)
        if self.train:
            waveform = self.augment(waveform)
        return (
            self.features(waveform),
            torch.tensor(float(label)),
            torch.tensor(teacher_logit, dtype=torch.float32),
        )


def load_manifest_features(manifest: str, frontend: Dict, limit: Optional[int] = None) -> torch.Tensor:
    """Un-augmented features of the first `limit` clips, stacked `(N, 1, frames, mels)`."""
    dataset = VuAudioDataset(manifest, frontend, train=False)
    count = len(dataset) if limit is None else min(limit, len(dataset))
    return torch.stack([dataset[index][0] for index in range(count)])
