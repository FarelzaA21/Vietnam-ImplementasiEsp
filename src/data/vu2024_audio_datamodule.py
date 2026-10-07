from __future__ import annotations

from typing import Any, Dict, Optional

from lightning import LightningDataModule
from torch.utils.data import DataLoader

from src.data.components.vu2024_audio_dataset import VuAudioDataset


class VuAudioDataModule(LightningDataModule):
    """Vu et al. (2024) wav clips -> log-mel, for the ESP32 student.

    Splits follow the paper's release exactly (train/valid of the unbalanced Vietnam set);
    the test manifest defaults to the sliding-window recordings, the only test split that
    shares no source recording with training.
    """

    def __init__(
        self,
        train_manifest: str,
        valid_manifest: str,
        test_manifest: str,
        frontend: Dict,
        batch_size: int = 32,
        gain_db: float = 6.0,
        num_workers: int = 0,
        pin_memory: bool = False,
        persistent_workers: bool = False,
    ) -> None:
        super().__init__()
        self.save_hyperparameters(logger=False)

        self.data_train: Optional[VuAudioDataset] = None
        self.data_val: Optional[VuAudioDataset] = None
        self.data_test: Optional[VuAudioDataset] = None
        self.batch_size_per_device = batch_size

    def setup(self, stage: Optional[str] = None) -> None:
        if self.trainer is not None and self.hparams.batch_size % self.trainer.world_size != 0:
            raise RuntimeError(
                f"Batch size ({self.hparams.batch_size}) is not divisible by the number of devices ({self.trainer.world_size})."
            )

        if self.data_train is not None and self.data_val is not None and self.data_test is not None:
            return

        frontend = dict(self.hparams.frontend)
        self.data_train = VuAudioDataset(self.hparams.train_manifest, frontend, train=True, gain_db=self.hparams.gain_db)
        self.data_val = VuAudioDataset(self.hparams.valid_manifest, frontend)
        self.data_test = VuAudioDataset(self.hparams.test_manifest, frontend)

        if self.trainer is not None:
            self.batch_size_per_device = self.hparams.batch_size // self.trainer.world_size

    @property
    def num_classes(self) -> int:
        return 2

    def _loader(self, dataset: VuAudioDataset, shuffle: bool, drop_last: bool = False) -> DataLoader[Any]:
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
        return self._loader(self.data_train, shuffle=True, drop_last=True)

    def val_dataloader(self) -> DataLoader[Any]:
        # Every validation clip counts: 17 positives leave no room to drop a batch.
        return self._loader(self.data_val, shuffle=False)

    def test_dataloader(self) -> DataLoader[Any]:
        return self._loader(self.data_test, shuffle=False)
