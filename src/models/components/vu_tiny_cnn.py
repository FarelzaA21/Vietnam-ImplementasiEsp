"""Small log-mel CNN that stands in for the Vu et al. (2024) AlexNet on an ESP32.

The paper model (AlexNet on 224x224 seewave JPEGs) needs ~7.3 MB of int8 weights and
~660 M MACs per 6 s clip, which no ESP32 runs in real time. This student keeps the task
(one gunshot/noise decision per 6 s, 16 kHz clip) but reads a log-mel patch computed on
the device instead of a rendered image, and is trained by distillation from the AlexNet.

Architecture (depthwise-separable, as the DS-CNN on the `tinyml-20descriptor` branch):

- Conv2D stem 3x3, stride ``stem_stride`` -> BN -> ReLU,
- ``num_blocks`` DW 3x3 -> BN -> ReLU -> PW 1x1 -> BN -> ReLU blocks; the blocks listed in
  ``strided_blocks`` downsample by 2 in both axes, the first of them widens to ``head_channels``,
- mean over frequency, then max over time -> Dropout -> FC(1).

The time-max head is the one change from the DS-CNN: a gunshot fills a few frames of a
6 s clip, and a global average would dilute it by the ratio of event to clip length.
Every inference op has an int8 TFLite Micro kernel (CONV_2D, DEPTHWISE_CONV_2D, MEAN,
REDUCE_MAX, FULLY_CONNECTED, LOGISTIC); BatchNorm is folded at export.
"""

from __future__ import annotations

from typing import List, Sequence

import torch
from torch import nn


class DepthwiseSeparableBlock(nn.Module):
    """One DW(3x3) + PW(1x1) block with BN/ReLU after each conv."""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        self.depthwise = nn.Conv2d(
            in_channels, in_channels, kernel_size=3, stride=stride, padding=1, groups=in_channels, bias=False
        )
        self.bn_dw = nn.BatchNorm2d(in_channels)
        self.act_dw = nn.ReLU(inplace=True)
        self.pointwise = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        self.bn_pw = nn.BatchNorm2d(out_channels)
        self.act_pw = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.act_dw(self.bn_dw(self.depthwise(x)))
        return self.act_pw(self.bn_pw(self.pointwise(x)))


class VuTinyCNN(nn.Module):
    """Log-mel ``(B, 1, frames, mels)`` -> one gunshot logit ``(B,)``.

    :param base_channels: stem width.
    :param head_channels: width from the first strided block onward.
    :param num_blocks: number of depthwise-separable blocks.
    :param strided_blocks: indices of the blocks that downsample by 2.
    :param stem_stride: stride of the stem conv (time, mel).
    :param dropout: dropout before the final FC (training only).
    """

    def __init__(
        self,
        base_channels: int = 16,
        head_channels: int = 32,
        num_blocks: int = 4,
        strided_blocks: Sequence[int] = (0, 2),
        stem_stride: Sequence[int] = (2, 2),
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        if any(not 0 <= index < num_blocks for index in strided_blocks):
            raise ValueError(f"strided_blocks {list(strided_blocks)} outside [0, {num_blocks})")

        self.stem = nn.Sequential(
            nn.Conv2d(1, base_channels, kernel_size=3, stride=tuple(stem_stride), padding=1, bias=False),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True),
        )

        blocks: List[nn.Module] = []
        channels = base_channels
        for index in range(num_blocks):
            if index in strided_blocks:
                blocks.append(DepthwiseSeparableBlock(channels, head_channels, stride=2))
                channels = head_channels
            else:
                blocks.append(DepthwiseSeparableBlock(channels, channels, stride=1))
        self.blocks = nn.Sequential(*blocks)

        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 4:
            raise ValueError(f"expected (B, 1, frames, mels), got {tuple(x.shape)}")
        x = self.blocks(self.stem(x))
        x = x.mean(dim=3)  # (B, C, T): average the mel axis
        x = x.amax(dim=2)  # (B, C): keep the loudest moment in the clip
        return self.classifier(self.dropout(x)).squeeze(-1)


if __name__ == "__main__":
    _ = VuTinyCNN()
