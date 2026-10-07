"""Log-mel frontend for the gunshot detector, written to be bit-reproducible in C.

Every operation here has a 1:1 CMSIS-DSP counterpart (TASK_gunshot.md
section 5), and the processing order is frozen:

1. s16 PCM -> float32 by dividing by 32768 (the dataset/soundfile already
   does exactly this; the C code does ``x / 32768.0f``),
2. frame into ``num_frames`` frames of ``win_length`` samples every
   ``hop_length`` samples (left-aligned, no centering/reflection padding),
3. multiply by a periodic Hann window of length ``win_length``,
4. zero-pad each frame to ``n_fft`` and take the real FFT
   (``arm_rfft_fast_f32`` in C),
5. power spectrum ``re^2 + im^2`` (no sqrt - cheaper on the MCU),
6. multiply by a triangular HTK-mel filterbank (generated ONCE here; the
   same matrix is emitted as a const C table by the Phase 5 codegen),
7. natural log of ``(mel_power + log_offset)``,
8. scalar global normalization ``(x - mean) / std`` with train-set
   statistics frozen in ``configs/frontend/melspec_16k.yaml``,
9. optional int8 quantization ``clamp(round(x / scale) + zero_point)``.

Float results only need to agree with C within a small tolerance; the int8
tensors after step 9 must match the C output exactly on the golden clips.
"""

from __future__ import annotations

import math

import torch

#: int8 clamp bounds of the quantized feature tensor.
QMIN, QMAX = -128, 127


def hann_window(win_length: int) -> torch.Tensor:
    """Periodic Hann window, the exact table later emitted to C.

    :param win_length: window length in samples.
    :return: float32 tensor of shape ``(win_length,)``.
    """
    n = torch.arange(win_length, dtype=torch.float64)
    window = 0.5 - 0.5 * torch.cos(2.0 * math.pi * n / win_length)
    return window.to(torch.float32)


def hz_to_mel(hz: torch.Tensor) -> torch.Tensor:
    """HTK mel scale (2595 * log10(1 + f/700)).

    :param hz: frequencies in Hz.
    :return: frequencies in mel.
    """
    return 2595.0 * torch.log10(1.0 + hz / 700.0)


def mel_to_hz(mel: torch.Tensor) -> torch.Tensor:
    """Inverse HTK mel scale.

    :param mel: frequencies in mel.
    :return: frequencies in Hz.
    """
    return 700.0 * (torch.pow(10.0, mel / 2595.0) - 1.0)


def mel_filterbank(
    sample_rate: int, n_fft: int, n_mels: int, f_min: float, f_max: float
) -> torch.Tensor:
    """Triangular HTK-mel filterbank on the power-spectrum bins.

    Filter edges are placed uniformly on the mel scale and the triangles are
    sampled at the continuous FFT-bin frequencies (no integer-bin snapping),
    with no area normalization. This exact matrix is what the Phase 5
    codegen dumps into ``frontend_tables.h``.

    :param sample_rate: audio sample rate in Hz.
    :param n_fft: FFT size; the filterbank covers ``n_fft // 2 + 1`` bins.
    :param n_mels: number of mel bands.
    :param f_min: lower edge of the first band, Hz.
    :param f_max: upper edge of the last band, Hz.
    :return: float32 tensor of shape ``(n_mels, n_fft // 2 + 1)``.
    """
    mel_edges = torch.linspace(
        hz_to_mel(torch.tensor(float(f_min), dtype=torch.float64)),
        hz_to_mel(torch.tensor(float(f_max), dtype=torch.float64)),
        n_mels + 2,
        dtype=torch.float64,
    )
    hz_edges = mel_to_hz(mel_edges)
    bin_freqs = torch.arange(n_fft // 2 + 1, dtype=torch.float64) * sample_rate / n_fft

    filterbank = torch.zeros(n_mels, n_fft // 2 + 1, dtype=torch.float64)
    for band in range(n_mels):
        left, center, right = hz_edges[band], hz_edges[band + 1], hz_edges[band + 2]
        rising = (bin_freqs - left) / (center - left)
        falling = (right - bin_freqs) / (right - center)
        filterbank[band] = torch.clamp(torch.minimum(rising, falling), min=0.0)
    return filterbank.to(torch.float32)


class MelSpecFrontend:
    """Deterministic waveform -> normalized log-mel features (C-mirrorable).

    Instances are stateless after construction and safe to share across
    dataloader workers. All parameters come from
    ``configs/frontend/melspec_16k.yaml`` - construct with
    ``MelSpecFrontend(**cfg.frontend)``.
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        n_fft: int = 512,
        win_length: int = 400,
        hop_length: int = 160,
        n_mels: int = 32,
        f_min: float = 50.0,
        f_max: float = 7800.0,
        num_frames: int = 96,
        log_offset: float = 1.0e-6,
        norm_mean: float = 0.0,
        norm_std: float = 1.0,
        quant_scale: float = 0.03125,
        quant_zero_point: int = 0,
    ) -> None:
        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.win_length = win_length
        self.hop_length = hop_length
        self.n_mels = n_mels
        self.f_min = f_min
        self.f_max = f_max
        self.num_frames = num_frames
        self.log_offset = log_offset
        self.norm_mean = norm_mean
        self.norm_std = norm_std
        self.quant_scale = quant_scale
        self.quant_zero_point = quant_zero_point

        self.window = hann_window(win_length)
        self.filterbank = mel_filterbank(sample_rate, n_fft, n_mels, f_min, f_max)

    @property
    def context_samples(self) -> int:
        """Number of input samples one feature tensor consumes (15600)."""
        return (self.num_frames - 1) * self.hop_length + self.win_length

    def __call__(self, waveform: torch.Tensor) -> torch.Tensor:
        """Compute normalized log-mel features for one context window.

        :param waveform: float32 mono tensor of exactly ``context_samples``
            samples, already scaled to [-1, 1] (s16 / 32768).
        :return: float32 tensor of shape ``(num_frames, n_mels)``.
        """
        if waveform.ndim != 1 or waveform.numel() != self.context_samples:
            raise ValueError(
                f"expected mono waveform of {self.context_samples} samples, "
                f"got shape {tuple(waveform.shape)}"
            )
        frames = waveform.unfold(0, self.win_length, self.hop_length)  # (96, 400)
        frames = frames * self.window
        padded = torch.nn.functional.pad(frames, (0, self.n_fft - self.win_length))
        spectrum = torch.fft.rfft(padded.to(torch.float32), n=self.n_fft, dim=-1)
        power = spectrum.real.square() + spectrum.imag.square()  # (96, 257)
        mel_power = power @ self.filterbank.T  # (96, 32)
        log_mel = torch.log(mel_power + self.log_offset)
        return (log_mel - self.norm_mean) / self.norm_std

    def quantize_int8(self, features: torch.Tensor) -> torch.Tensor:
        """Quantize normalized features to int8 exactly as the C code will.

        Rounding is round-half-away-from-zero (C ``roundf``), NOT torch's
        default round-half-to-even, so Python and C agree on ties.

        :param features: float32 normalized features.
        :return: int8 tensor of the same shape.
        """
        scaled = features / self.quant_scale
        rounded = torch.where(scaled >= 0, torch.floor(scaled + 0.5), torch.ceil(scaled - 0.5))
        return torch.clamp(rounded + self.quant_zero_point, QMIN, QMAX).to(torch.int8)
