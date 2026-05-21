from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import torch
from lightning import LightningDataModule
from torch.utils.data import DataLoader, Dataset, Subset

from src.data.components.gunshot_audio_dataset import GunshotAudioDataset


class GunshotAudioDataModule(LightningDataModule):
    def __init__(
        self,
        data_dir: str = "data/Gunshot audio dataset",
        train_val_test_split: Tuple[float, float, float] = (0.7, 0.15, 0.15),
        batch_size: int = 16,
        sample_rate: int = 16_000,
        clip_duration: float = 1.5,
        file_extensions: Sequence[str] = (".wav", ".WAV"),
        num_workers: int = 0,
        pin_memory: bool = False,
        persistent_workers: bool = False,
    ) -> None:
        super().__init__()
        self.save_hyperparameters(logger=False)

        self.data_train: Optional[Dataset[Any]] = None
        self.data_val: Optional[Dataset[Any]] = None
        self.data_test: Optional[Dataset[Any]] = None
        self.class_names: list[str] = []
        self.batch_size_per_device = batch_size

    def _discover_class_names(self) -> list[str]:
        root_dir = Path(self.hparams.data_dir)
        if not root_dir.exists():
            return []
        return [path.name for path in sorted(root_dir.iterdir()) if path.is_dir()]

    @property
    def num_classes(self) -> int:
        if not self.class_names:
            self.class_names = self._discover_class_names()
        if not self.class_names:
            raise FileNotFoundError(f"No class folders were found under {self.hparams.data_dir}")
        return len(self.class_names)

    def prepare_data(self) -> None:
        Path(self.hparams.data_dir).mkdir(parents=True, exist_ok=True)
        self.class_names = self._discover_class_names()

    def _build_splits(self, dataset: GunshotAudioDataset) -> Tuple[Subset[Any], Subset[Any], Subset[Any]]:
        split_ratios = torch.tensor(self.hparams.train_val_test_split, dtype=torch.float32)
        split_ratios = split_ratios / split_ratios.sum()

        generator = torch.Generator().manual_seed(42)
        train_indices: list[int] = []
        val_indices: list[int] = []
        test_indices: list[int] = []

        class_to_indices: dict[int, list[int]] = {index: [] for index in range(len(dataset.class_names))}
        for sample_index, (_, label) in enumerate(dataset.samples):
            class_to_indices[label].append(sample_index)

        for indices in class_to_indices.values():
            if not indices:
                continue

            shuffled = torch.tensor(indices)[torch.randperm(len(indices), generator=generator)].tolist()
            train_count = int(round(len(shuffled) * float(split_ratios[0])))
            val_count = int(round(len(shuffled) * float(split_ratios[1])))
            train_count = min(train_count, len(shuffled))
            val_count = min(val_count, max(0, len(shuffled) - train_count))
            test_count = len(shuffled) - train_count - val_count

            train_indices.extend(shuffled[:train_count])
            val_indices.extend(shuffled[train_count : train_count + val_count])
            test_indices.extend(shuffled[train_count + val_count : train_count + val_count + test_count])

        return Subset(dataset, train_indices), Subset(dataset, val_indices), Subset(dataset, test_indices)

    def setup(self, stage: Optional[str] = None) -> None:
        if self.trainer is not None and self.hparams.batch_size % self.trainer.world_size != 0:
            raise RuntimeError(
                f"Batch size ({self.hparams.batch_size}) is not divisible by the number of devices ({self.trainer.world_size})."
            )

        if self.data_train is not None and self.data_val is not None and self.data_test is not None:
            return

        if not self.class_names:
            self.class_names = self._discover_class_names()

        dataset = GunshotAudioDataset(
            root_dir=self.hparams.data_dir,
            sample_rate=self.hparams.sample_rate,
            clip_duration=self.hparams.clip_duration,
            file_extensions=self.hparams.file_extensions,
        )
        self.class_names = dataset.class_names
        self.data_train, self.data_val, self.data_test = self._build_splits(dataset)

        if self.trainer is not None:
            self.batch_size_per_device = self.hparams.batch_size // self.trainer.world_size

    def train_dataloader(self) -> DataLoader[Any]:
        return DataLoader(
            dataset=self.data_train,
            batch_size=self.batch_size_per_device,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            persistent_workers=self.hparams.persistent_workers,
            shuffle=True,
        )

    def val_dataloader(self) -> DataLoader[Any]:
        return DataLoader(
            dataset=self.data_val,
            batch_size=self.batch_size_per_device,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            persistent_workers=self.hparams.persistent_workers,
            shuffle=False,
        )

    def test_dataloader(self) -> DataLoader[Any]:
        return DataLoader(
            dataset=self.data_test,
            batch_size=self.batch_size_per_device,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            persistent_workers=self.hparams.persistent_workers,
            shuffle=False,
        )

    def teardown(self, stage: Optional[str] = None) -> None:
        pass

    def state_dict(self) -> Dict[Any, Any]:
        return {}

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        pass


if __name__ == "__main__":
    _ = GunshotAudioDataModule()