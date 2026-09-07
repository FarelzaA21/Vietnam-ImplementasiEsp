from __future__ import annotations

from pathlib import Path
from typing import List, Sequence, Tuple

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_transform(
    image_size: int = 224,
    train: bool = False,
    color_jitter: float = 0.0,
    resize_mode: str = "direct",
) -> transforms.Compose:
    """Replicate the gibbonNetR transform chains from `train_CNN_binary.R`.

    AlexNet / VGG16:  to_tensor -> resize(c(224, 224)) -> color_jitter -> normalize
    ResNet:           to_tensor -> color_jitter -> resize(256) -> center_crop(224) -> normalize

    Note the jitter sits on opposite sides of the resize in the two branches, and appears
    only in the training loader (the validation loader omits it in both branches).

    `color_jitter` defaults to 0.0 because gibbonNetR defaults brightness/contrast/saturation
    to 0 and the paper's driver script never overrides them - the jitter described as
    augmentation in section 2.5.3 is a no-op in the published runs. There is no hue term.
    """
    jitter = (
        transforms.ColorJitter(
            brightness=color_jitter,
            contrast=color_jitter,
            saturation=color_jitter,
        )
        if train and color_jitter > 0.0
        else None
    )

    steps: List[torch.nn.Module] = [transforms.ToTensor()]

    if resize_mode == "direct":
        steps.append(transforms.Resize((image_size, image_size)))
        if jitter is not None:
            steps.append(jitter)
    elif resize_mode == "center_crop":
        if jitter is not None:
            steps.append(jitter)
        steps.append(transforms.Resize(int(round(image_size * 256 / 224))))
        steps.append(transforms.CenterCrop(image_size))
    else:
        raise ValueError(f"resize_mode must be 'direct' or 'center_crop', got '{resize_mode}'")

    steps.append(transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD))
    return transforms.Compose(steps)


class VuSpectrogramDataset(Dataset[Tuple[torch.Tensor, torch.Tensor]]):
    """Binary gunshot/noise spectrogram images laid out as ``<root>/<class>/*.jpg``.

    `gunshot` is the positive class (label 1) so that precision/recall/F1 match the
    orientation reported in the paper; `noise` is the negative class (label 0).
    """

    def __init__(
        self,
        root_dir: str | Path,
        positive_class: str = "gunshot",
        negative_class: str = "noise",
        image_size: int = 224,
        train: bool = False,
        color_jitter: float = 0.0,
        resize_mode: str = "direct",
        file_extensions: Sequence[str] = (".jpg", ".jpeg", ".png"),
    ) -> None:
        self.root_dir = Path(root_dir)
        if not self.root_dir.is_dir():
            raise FileNotFoundError(f"Spectrogram directory not found: {self.root_dir}")

        self.positive_class = positive_class
        self.negative_class = negative_class
        self.transform = build_transform(image_size, train, color_jitter, resize_mode)

        self.samples: List[Tuple[Path, int]] = []
        for class_name, label in ((negative_class, 0), (positive_class, 1)):
            class_dir = self.root_dir / class_name
            if not class_dir.is_dir():
                raise FileNotFoundError(f"Missing class folder: {class_dir}")

            paths: set[Path] = set()
            for extension in file_extensions:
                paths.update(class_dir.glob(f"*{extension}"))
                paths.update(class_dir.glob(f"*{extension.upper()}"))
            self.samples.extend((path, label) for path in sorted(paths))

        if not self.samples:
            raise FileNotFoundError(f"No spectrogram images found under {self.root_dir}")

    @property
    def num_positive(self) -> int:
        return sum(label for _, label in self.samples)

    @property
    def num_negative(self) -> int:
        return len(self.samples) - self.num_positive

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        image_path, label = self.samples[index]
        with Image.open(image_path) as image:
            tensor = self.transform(image.convert("RGB"))
        return tensor, torch.tensor(float(label), dtype=torch.float32)
