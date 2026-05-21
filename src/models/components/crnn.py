from __future__ import annotations

import torch
from torch import nn

try:
    from torch.serialization import add_safe_globals
except ImportError:  # pragma: no cover - older torch versions
    add_safe_globals = None


class CRNNBackbone(nn.Module):
    def __init__(
        self,
        num_classes: int,
        n_fft: int = 512,
        hop_length: int = 160,
        conv_channels: int = 64,
        gru_hidden_size: int = 128,
        gru_layers: int = 2,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.register_buffer("window", torch.hann_window(n_fft), persistent=False)

        self.feature_extractor = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
            nn.Dropout2d(dropout),
            nn.Conv2d(32, conv_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(conv_channels),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
            nn.Dropout2d(dropout),
        )
        self.rnn = nn.GRU(
            input_size=conv_channels,
            hidden_size=gru_hidden_size,
            num_layers=gru_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if gru_layers > 1 else 0.0,
        )
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(gru_hidden_size * 2, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 2:
            x = x.unsqueeze(1)
        if x.dim() != 3:
            raise ValueError(f"Expected a waveform tensor with shape [batch, channels, time], got {tuple(x.shape)}")

        x = x.squeeze(1)
        spectrogram = torch.stft(
            x,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.n_fft,
            window=self.window.to(x.device),
            return_complex=True,
            center=True,
        )
        spectrogram = torch.log1p(spectrogram.abs()).unsqueeze(1)

        features = self.feature_extractor(spectrogram)
        features = features.mean(dim=2)
        features = features.permute(0, 2, 1)

        sequence_output, _ = self.rnn(features)
        embeddings = sequence_output.mean(dim=1)
        return self.classifier(embeddings)


if add_safe_globals is not None:
    add_safe_globals([CRNNBackbone])


if __name__ == "__main__":
    _ = CRNNBackbone(num_classes=9)