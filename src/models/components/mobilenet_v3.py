from __future__ import annotations

import math
from typing import Literal

import torch
from torch import nn
from torchvision.models import (
    MobileNet_V3_Large_Weights,
    MobileNet_V3_Small_Weights,
    mobilenet_v3_large,
    mobilenet_v3_small,
)

try:
    from torch.serialization import add_safe_globals
except ImportError:  # pragma: no cover - older torch versions
    add_safe_globals = None


def _build_mel_filterbank(
    sample_rate: int,
    n_fft: int,
    n_mels: int,
    f_min: float = 0.0,
    f_max: float | None = None,
) -> torch.Tensor:
    if f_max is None:
        f_max = sample_rate / 2.0

    def hz_to_mel(hz: torch.Tensor) -> torch.Tensor:
        return 2595.0 * torch.log10(1.0 + hz / 700.0)

    def mel_to_hz(mel: torch.Tensor) -> torch.Tensor:
        return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)

    mel_min = hz_to_mel(torch.tensor(f_min))
    mel_max = hz_to_mel(torch.tensor(f_max))
    mel_points = torch.linspace(mel_min.item(), mel_max.item(), n_mels + 2)
    hz_points = mel_to_hz(mel_points)

    bins = torch.floor((n_fft + 1) * hz_points / sample_rate).long()
    bins = bins.clamp(min=0, max=n_fft // 2)

    filterbank = torch.zeros(n_mels, n_fft // 2 + 1)
    for m in range(1, n_mels + 1):
        left, center, right = bins[m - 1].item(), bins[m].item(), bins[m + 1].item()
        if center == left:
            center = left + 1
        if right == center:
            right = center + 1
        for k in range(left, center):
            filterbank[m - 1, k] = (k - left) / max(1, (center - left))
        for k in range(center, right):
            filterbank[m - 1, k] = (right - k) / max(1, (right - center))
    return filterbank


class MobileNetV3Backbone(nn.Module):
    def __init__(
        self,
        num_classes: int,
        variant: Literal["small", "large"] = "small",
        pretrained: bool = True,
        sample_rate: int = 16_000,
        n_fft: int = 1024,
        hop_length: int = 256,
        n_mels: int = 128,
        f_min: float = 0.0,
        f_max: float | None = None,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.n_mels = n_mels

        self.register_buffer("window", torch.hann_window(n_fft), persistent=False)
        mel_filterbank = _build_mel_filterbank(sample_rate, n_fft, n_mels, f_min, f_max)
        self.register_buffer("mel_filterbank", mel_filterbank, persistent=False)

        if variant == "small":
            weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
            self.backbone = mobilenet_v3_small(weights=weights)
        elif variant == "large":
            weights = MobileNet_V3_Large_Weights.IMAGENET1K_V1 if pretrained else None
            self.backbone = mobilenet_v3_large(weights=weights)
        else:
            raise ValueError(f"Unsupported MobileNetV3 variant: {variant}")

        first_conv = self.backbone.features[0][0]
        new_first_conv = nn.Conv2d(
            in_channels=1,
            out_channels=first_conv.out_channels,
            kernel_size=first_conv.kernel_size,
            stride=first_conv.stride,
            padding=first_conv.padding,
            bias=first_conv.bias is not None,
        )
        if pretrained:
            with torch.no_grad():
                new_first_conv.weight.copy_(first_conv.weight.mean(dim=1, keepdim=True))
        self.backbone.features[0][0] = new_first_conv

        classifier_in_features = self.backbone.classifier[0].in_features
        hidden_features = self.backbone.classifier[0].out_features
        self.backbone.classifier = nn.Sequential(
            nn.Linear(classifier_in_features, hidden_features),
            nn.Hardswish(inplace=True),
            nn.Dropout(p=dropout, inplace=True),
            nn.Linear(hidden_features, num_classes),
        )

    def _waveform_to_log_mel(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 3 and x.size(1) == 1:
            x = x.squeeze(1)
        if x.dim() != 2:
            raise ValueError(
                f"Expected a waveform tensor with shape [batch, time] or [batch, 1, time], got {tuple(x.shape)}"
            )

        spectrogram = torch.stft(
            x,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.n_fft,
            window=self.window.to(x.device),
            return_complex=True,
            center=True,
        )
        power = spectrogram.abs().pow(2)
        mel = torch.matmul(self.mel_filterbank.to(power.device), power)
        log_mel = torch.log1p(mel)

        mean = log_mel.mean(dim=(-1, -2), keepdim=True)
        std = log_mel.std(dim=(-1, -2), keepdim=True).clamp(min=1e-5)
        log_mel = (log_mel - mean) / std

        return log_mel.unsqueeze(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self._waveform_to_log_mel(x)
        return self.backbone(features)


if add_safe_globals is not None:
    add_safe_globals([MobileNetV3Backbone])


if __name__ == "__main__":
    model = MobileNetV3Backbone(num_classes=9, pretrained=False)
    sample = torch.randn(2, 1, 16_000)
    out = model(sample)
    assert out.shape == (2, 9), out.shape
