from __future__ import annotations

import wave
from pathlib import Path
from typing import List, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset


def _load_waveform(path: Path, max_seconds: float | None = None) -> Tuple[torch.Tensor, int]:
    with wave.open(str(path), "rb") as wav_file:
        sample_rate = wav_file.getframerate()
        num_channels = wav_file.getnchannels()
        sample_width = wav_file.getsampwidth()
        total_frames = wav_file.getnframes()

        if max_seconds is not None and max_seconds > 0:
            max_frames = max(1, int(round(sample_rate * max_seconds)))
            if total_frames > max_frames:
                start = (total_frames - max_frames) // 2
                wav_file.setpos(start)
                frame_count = max_frames
            else:
                frame_count = total_frames
        else:
            frame_count = total_frames

        raw_audio = wav_file.readframes(frame_count)

    if sample_width == 1:
        audio = np.frombuffer(raw_audio, dtype=np.uint8).astype(np.float32)
        audio = (audio - 128.0) / 128.0
    elif sample_width == 2:
        audio = np.frombuffer(raw_audio, dtype=np.int16).astype(np.float32)
        audio = audio / 32768.0
    elif sample_width == 4:
        audio = np.frombuffer(raw_audio, dtype=np.int32).astype(np.float32)
        audio = audio / 2147483648.0
    else:
        raise ValueError(f"Unsupported sample width: {sample_width} bytes")

    if num_channels > 1:
        audio = audio.reshape(-1, num_channels).mean(axis=1)

    waveform = torch.from_numpy(audio.copy())
    return waveform, sample_rate


def _resample_waveform(waveform: torch.Tensor, original_rate: int, target_rate: int) -> torch.Tensor:
    if original_rate == target_rate:
        return waveform

    target_length = max(1, int(round(waveform.shape[-1] * target_rate / original_rate)))
    waveform = waveform.view(1, 1, -1)
    waveform = F.interpolate(waveform, size=target_length, mode="linear", align_corners=False)
    return waveform.view(-1)


def _adjust_length(waveform: torch.Tensor, num_samples: int) -> torch.Tensor:
    current_length = waveform.shape[-1]
    if current_length == num_samples:
        return waveform

    if current_length > num_samples:
        start = (current_length - num_samples) // 2
        return waveform[start : start + num_samples]

    pad_amount = num_samples - current_length
    return F.pad(waveform, (0, pad_amount))


class GunshotAudioDataset(Dataset[Tuple[torch.Tensor, torch.Tensor]]):
    def __init__(
        self,
        root_dir: str | Path,
        sample_rate: int = 16_000,
        clip_duration: float = 1.5,
        file_extensions: Sequence[str] = (".wav", ".WAV"),
    ) -> None:
        self.root_dir = Path(root_dir)
        self.sample_rate = sample_rate
        self.clip_duration = clip_duration
        self.clip_samples = max(1, int(round(sample_rate * clip_duration)))
        self.file_extensions = tuple(file_extensions)

        self.class_names = [path.name for path in sorted(self.root_dir.iterdir()) if path.is_dir()]
        self.class_to_idx = {class_name: index for index, class_name in enumerate(self.class_names)}

        self.samples: List[Tuple[Path, int]] = []
        for class_name in self.class_names:
            class_dir = self.root_dir / class_name
            for extension in self.file_extensions:
                for audio_path in sorted(class_dir.glob(f"*{extension}")):
                    self.samples.append((audio_path, self.class_to_idx[class_name]))

        if not self.samples:
            raise FileNotFoundError(f"No audio files were found under {self.root_dir}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        audio_path, label = self.samples[index]
        read_seconds = self.clip_duration + 0.1
        waveform, original_rate = _load_waveform(audio_path, max_seconds=read_seconds)
        waveform = _resample_waveform(waveform, original_rate, self.sample_rate)
        waveform = _adjust_length(waveform, self.clip_samples)
        waveform = waveform.unsqueeze(0)
        return waveform.float(), torch.tensor(label, dtype=torch.long)