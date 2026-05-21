from __future__ import annotations

from typing import Optional

import torch
from torch import nn

from src.models.components.mel_feature import LogMelSpectrogram

try:
    from torch.serialization import add_safe_globals
except ImportError:  # pragma: no cover - older torch versions
    add_safe_globals = None

try:
    import timm
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "RepViTBackbone requires the `timm` package. Install with `pip install timm`."
    ) from exc


class RepViTBackbone(nn.Module):
    """Waveform-in, logits-out classifier built on a timm RepViT backbone.

    Loose coupling: the mel feature frontend is a swappable `nn.Module`, and the
    backbone is any timm RepViT variant (or any timm model name that accepts
    `in_chans=1`). Pass `feature_extractor` to plug in a different frontend; pass
    `model_name` to pick a different backbone.
    """

    def __init__(
        self,
        num_classes: int,
        model_name: str = "repvit_m0_9",
        pretrained: bool = True,
        drop_rate: float = 0.0,
        distillation: bool = True,
        # Mel frontend params (used only if `feature_extractor` is None)
        sample_rate: int = 16_000,
        n_fft: int = 1024,
        hop_length: int = 256,
        n_mels: int = 128,
        f_min: float = 0.0,
        f_max: float | None = None,
        feature_extractor: Optional[nn.Module] = None,
    ) -> None:
        super().__init__()

        self.feature_extractor = feature_extractor or LogMelSpectrogram(
            sample_rate=sample_rate,
            n_fft=n_fft,
            hop_length=hop_length,
            n_mels=n_mels,
            f_min=f_min,
            f_max=f_max,
        )

        self.backbone = timm.create_model(
            model_name,
            pretrained=pretrained,
            num_classes=num_classes,
            in_chans=1,
            drop_rate=drop_rate,
            distillation=distillation,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.feature_extractor(x)
        return self.backbone(features)


if add_safe_globals is not None:
    add_safe_globals([RepViTBackbone])


if __name__ == "__main__":
    model = RepViTBackbone(num_classes=9, pretrained=False)
    sample = torch.randn(2, 1, 16_000)
    out = model(sample)
    assert out.shape == (2, 9), out.shape
    print("RepViTBackbone OK:", out.shape)
