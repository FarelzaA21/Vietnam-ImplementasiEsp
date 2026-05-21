from pathlib import Path

import pytest
import torch

from src.data.gunshot_datamodule import GunshotAudioDataModule


@pytest.mark.parametrize("batch_size", [8, 16])
def test_gunshot_audio_datamodule(batch_size: int) -> None:
    """Smoke tests the gunshot audio datamodule and verifies the dataloader contract."""
    data_dir = "data/Gunshot audio dataset"

    dm = GunshotAudioDataModule(data_dir=data_dir, batch_size=batch_size)
    dm.prepare_data()

    assert not dm.data_train and not dm.data_val and not dm.data_test
    assert Path(data_dir).exists()

    dm.setup()
    assert dm.data_train and dm.data_val and dm.data_test
    assert dm.train_dataloader() and dm.val_dataloader() and dm.test_dataloader()

    num_datapoints = len(dm.data_train) + len(dm.data_val) + len(dm.data_test)
    assert num_datapoints > 0
    assert dm.num_classes >= 2

    batch = next(iter(dm.train_dataloader()))
    x, y = batch
    assert 1 <= len(x) <= batch_size
    assert len(y) == len(x)
    assert x.dtype == torch.float32
    assert y.dtype == torch.int64
    assert x.ndim == 3
    assert x.shape[1] == 1
    assert y.max().item() < dm.num_classes
