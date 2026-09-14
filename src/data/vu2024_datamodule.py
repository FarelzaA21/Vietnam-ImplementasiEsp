from __future__ import annotations

from typing import Any, Optional

from lightning import LightningDataModule
from torch.utils.data import DataLoader

from src.data.components.vu2024_spectrogram_dataset import VuSpectrogramDataset


class VuSpectrogramDataModule(LightningDataModule):
    """Serves the Vu et al. (2024) spectrogram releases as explicit train/valid/test folders.

    The paper evaluates one trained model against several different test sets (the held-out
    sliding-window recordings, and the Belize corpus for generalizability), so the three splits
    are configured as independent directories rather than derived from a single root.
    """

    def __init__(
        self,
        train_dir: str,
        valid_dir: str,
        test_dir: str,
        batch_size: int = 32,
        image_size: int = 224,
        color_jitter: float = 0.0,
        architecture: str = "alexnet",
        positive_class: str = "gunshot",
        negative_class: str = "noise",
        num_workers: int = 0,
        pin_memory: bool = False,
        persistent_workers: bool = False,
    ) -> None:
        super().__init__()
        self.save_hyperparameters(logger=False)

        self.data_train: Optional[VuSpectrogramDataset] = None
        self.data_val: Optional[VuSpectrogramDataset] = None
        self.data_test: Optional[VuSpectrogramDataset] = None
        self.batch_size_per_device = batch_size

    @property
    def resize_mode(self) -> str:
        """gibbonNetR branches on `str_detect(architecture, "resnet")`: ResNets get
        resize(256) + center_crop(224), everything else resize(224, 224)."""
        return "center_crop" if "resnet" in self.hparams.architecture else "direct"

    def _build(self, directory: str, train: bool) -> VuSpectrogramDataset:
        return VuSpectrogramDataset(
            root_dir=directory,
            positive_class=self.hparams.positive_class,
            negative_class=self.hparams.negative_class,
            image_size=self.hparams.image_size,
            train=train,
            color_jitter=self.hparams.color_jitter,
            resize_mode=self.resize_mode,
        )

    def setup(self, stage: Optional[str] = None) -> None:
        if self.trainer is not None and self.hparams.batch_size % self.trainer.world_size != 0:
            raise RuntimeError(
                f"Batch size ({self.hparams.batch_size}) is not divisible by the number of devices ({self.trainer.world_size})."
            )

        if self.data_train is not None and self.data_val is not None and self.data_test is not None:
            return

        self.data_train = self._build(self.hparams.train_dir, train=True)
        self.data_val = self._build(self.hparams.valid_dir, train=False)
        self.data_test = self._build(self.hparams.test_dir, train=False)

        if self.trainer is not None:
            self.batch_size_per_device = self.hparams.batch_size // self.trainer.world_size

    @property
    def num_classes(self) -> int:
        """Two folders (gunshot/noise); the head still emits a single logit."""
        return 2

    @property
    def train_noise_ratio(self) -> float:
        """Negatives per positive in the training split, for reporting alongside `noise_weight`."""
        if self.data_train is None:
            raise RuntimeError("Call setup() before requesting the training class balance.")
        return self.data_train.num_negative / max(1, self.data_train.num_positive)

    def _loader(self, dataset: VuSpectrogramDataset, shuffle: bool, drop_last: bool = False) -> DataLoader[Any]:
        return DataLoader(
            dataset=dataset,
            batch_size=self.batch_size_per_device,
            drop_last=drop_last,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            persistent_workers=self.hparams.persistent_workers and self.hparams.num_workers > 0,
            shuffle=shuffle,
        )

    def train_dataloader(self) -> DataLoader[Any]:
        # gibbonNetR: dataloader(train_ds, batch_size, shuffle = TRUE, drop_last = TRUE)
        return self._loader(self.data_train, shuffle=True, drop_last=True)

    def val_dataloader(self) -> DataLoader[Any]:
        # gibbonNetR: dataloader(valid_ds, batch_size, shuffle = FALSE, drop_last = TRUE)
        return self._loader(self.data_val, shuffle=False, drop_last=True)

    def test_dataloader(self) -> DataLoader[Any]:
        # gibbonNetR: dataloader(test_ds, batch_size, shuffle = FALSE) - every clip is scored.
        return self._loader(self.data_test, shuffle=False, drop_last=False)
