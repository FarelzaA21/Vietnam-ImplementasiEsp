from __future__ import annotations

from typing import Literal

import torch
from torch import nn
from torchvision.models import (
    AlexNet_Weights,
    ResNet18_Weights,
    VGG16_Weights,
    alexnet,
    resnet18,
    vgg16,
)

try:
    from torch.serialization import add_safe_globals
except ImportError:  # pragma: no cover - older torch versions
    add_safe_globals = None

Architecture = Literal["alexnet", "vgg16", "resnet18"]

_BUILDERS = {
    "alexnet": (alexnet, AlexNet_Weights.IMAGENET1K_V1),
    "vgg16": (vgg16, VGG16_Weights.IMAGENET1K_V1),
    "resnet18": (resnet18, ResNet18_Weights.IMAGENET1K_V1),
}


class VuTransferCNN(nn.Module):
    """ImageNet-pretrained CNN with the gibbonNetR classifier head, per Vu et al. (2024).

    Transcribed from `train_CNN_binary.R`. gibbonNetR does not fine-tune the original
    ImageNet classifier - it discards it and substitutes a freshly initialised MLP whose
    width is architecture-specific, ending in *two* units of which only the first is read:

        forward = function(x) { self$model(x)[, 1] }

    That column is trained against labels assigned alphabetically by `image_folder_dataset`
    (`gunshot` -> 0, `noise` -> 1 after `as.double(x) - 1`), so `sigmoid(column 0)` is
    P(noise). The evaluation block then flips it with `Probability <- 1 - Probability`.
    We fold that flip into `forward` by negating the logit, which is mathematically
    identical and lets the rest of the pipeline keep `gunshot` as the positive class.
    """

    def __init__(
        self,
        architecture: Architecture = "alexnet",
        pretrained: bool = True,
        unfreeze: bool = False,
    ) -> None:
        super().__init__()

        if architecture not in _BUILDERS:
            raise ValueError(f"Unknown architecture '{architecture}', expected one of {sorted(_BUILDERS)}")

        builder, weights = _BUILDERS[architecture]
        self.architecture = architecture
        self.backbone = builder(weights=weights if pretrained else None)

        # gibbonNetR applies `par$requires_grad_(unfreeze.param)` to every pretrained
        # parameter *before* swapping in the new head, so the head stays trainable in both
        # conditions and `unfreeze=False` freezes only the pretrained layers.
        for parameter in self.backbone.parameters():
            parameter.requires_grad_(unfreeze)

        if architecture == "alexnet":
            self.backbone.classifier = nn.Sequential(
                nn.Dropout(0.5),
                nn.Linear(9216, 512),
                nn.ReLU(),
                nn.Linear(512, 256),
                nn.ReLU(),
                nn.Linear(256, 2),
            )
        elif architecture == "vgg16":
            self.backbone.classifier = nn.Sequential(
                nn.Dropout(0.5),
                nn.Linear(25088, 4096),
                nn.ReLU(),
                nn.Dropout(0.5),
                nn.Linear(4096, 4096),
                nn.ReLU(),
                nn.Linear(4096, 2),
            )
        else:
            self.backbone.fc = nn.Sequential(
                nn.Linear(self.backbone.fc.in_features, 1024),
                nn.ReLU(),
                nn.Linear(1024, 1024),
                nn.ReLU(),
                nn.Linear(1024, 2),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return -self.backbone(x)[:, 0]


if add_safe_globals is not None:
    add_safe_globals([VuTransferCNN])
