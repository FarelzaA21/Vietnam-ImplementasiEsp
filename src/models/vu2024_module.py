from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import torch
from lightning import LightningModule
from torchmetrics import MeanMetric
from torchmetrics.classification import BinaryAccuracy, BinaryAUROC

try:
    from torch.serialization import add_safe_globals
except ImportError:  # pragma: no cover - older torch versions
    add_safe_globals = None

DEFAULT_THRESHOLDS: Tuple[float, ...] = tuple(round(0.1 * i, 1) for i in range(11))


class Vu2024LitModule(LightningModule):
    """Binary gunshot detection following Vu et al. (2024), Ecological Indicators 167:112501.

    Two details are taken from the paper rather than from generic practice:

    * `noise_weight` reproduces the weighted loss of section 2.5.2. gibbonNetR passes it as
      `pos_weight` against labels where `noise` is 1, so it down-weights the negative class;
      applying it as a per-sample weight on negatives here is algebraically identical.
    * At test time the sigmoid outputs are swept across thresholds (the paper's driver passes
      `seq(0, 1, 0.1)`) and precision/recall/F1 are reported per threshold, because the
      headline numbers are all "best F1 over the sweep" rather than metrics at 0.5.
    """

    def __init__(
        self,
        net: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler,
        compile: bool = False,
        num_classes: int = 2,
        noise_weight: float = 0.25,
        thresholds: Sequence[float] = DEFAULT_THRESHOLDS,
        scheduler_interval: str = "step",
    ) -> None:
        super().__init__()
        if num_classes != 2:
            raise ValueError(f"Vu2024LitModule is a binary detector, got num_classes={num_classes}")
        self.save_hyperparameters(logger=False, ignore=["net"])

        self.net = net
        self.criterion = torch.nn.BCEWithLogitsLoss(reduction="none")

        self.train_acc = BinaryAccuracy()
        self.val_acc = BinaryAccuracy()
        self.test_acc = BinaryAccuracy()
        self.val_auroc = BinaryAUROC()
        self.test_auroc = BinaryAUROC()

        self.train_loss = MeanMetric()
        self.val_loss = MeanMetric()
        self.test_loss = MeanMetric()

        self._test_probs: List[torch.Tensor] = []
        self._test_targets: List[torch.Tensor] = []

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def on_train_start(self) -> None:
        self.val_loss.reset()
        self.val_acc.reset()
        self.val_auroc.reset()

    def model_step(
        self, batch: Tuple[torch.Tensor, torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x, y = batch
        logits = self.forward(x)
        # Weighted loss: positives keep weight 1.0, negatives are scaled by `noise_weight`.
        weights = torch.where(y > 0.5, torch.ones_like(y), torch.full_like(y, self.hparams.noise_weight))
        loss = (self.criterion(logits, y) * weights).mean()
        return loss, torch.sigmoid(logits), y

    def training_step(self, batch: Tuple[torch.Tensor, torch.Tensor], batch_idx: int) -> torch.Tensor:
        loss, probs, targets = self.model_step(batch)
        self.train_loss(loss)
        self.train_acc(probs, targets.int())
        self.log("train/loss", self.train_loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log("train/acc", self.train_acc, on_step=False, on_epoch=True, prog_bar=True)
        return loss

    def validation_step(self, batch: Tuple[torch.Tensor, torch.Tensor], batch_idx: int) -> None:
        loss, probs, targets = self.model_step(batch)
        self.val_loss(loss)
        self.val_acc(probs, targets.int())
        self.val_auroc(probs, targets.int())
        self.log("val/loss", self.val_loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log("val/acc", self.val_acc, on_step=False, on_epoch=True, prog_bar=True)
        self.log("val/auroc", self.val_auroc, on_step=False, on_epoch=True, prog_bar=True)

    def on_test_epoch_start(self) -> None:
        self._test_probs.clear()
        self._test_targets.clear()

    def test_step(self, batch: Tuple[torch.Tensor, torch.Tensor], batch_idx: int) -> None:
        loss, probs, targets = self.model_step(batch)
        self.test_loss(loss)
        self.test_acc(probs, targets.int())
        self.test_auroc(probs, targets.int())
        self.log("test/loss", self.test_loss, on_step=False, on_epoch=True)
        self.log("test/acc", self.test_acc, on_step=False, on_epoch=True)
        self.log("test/auroc", self.test_auroc, on_step=False, on_epoch=True, prog_bar=True)
        self._test_probs.append(probs.detach().float().cpu())
        self._test_targets.append(targets.detach().float().cpu())

    @staticmethod
    def sweep_thresholds(
        probs: torch.Tensor, targets: torch.Tensor, thresholds: Sequence[float]
    ) -> List[Dict[str, float]]:
        """Precision/recall/F1 at each threshold, mirroring the paper's `caret` reporting.

        gibbonNetR assigns the positive class with `Probability >= threshold`, so the
        comparison is inclusive.
        """
        positives = targets > 0.5
        rows: List[Dict[str, float]] = []
        for threshold in thresholds:
            predicted = probs >= threshold
            tp = int((predicted & positives).sum())
            fp = int((predicted & ~positives).sum())
            fn = int((~predicted & positives).sum())
            tn = int((~predicted & ~positives).sum())
            precision = tp / (tp + fp) if (tp + fp) else 0.0
            recall = tp / (tp + fn) if (tp + fn) else 0.0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
            rows.append(
                {
                    "threshold": float(threshold),
                    "precision": precision,
                    "recall": recall,
                    "f1": f1,
                    "specificity": tn / (tn + fp) if (tn + fp) else 0.0,
                    "tp": tp,
                    "fp": fp,
                    "fn": fn,
                    "tn": tn,
                }
            )
        return rows

    def on_test_epoch_end(self) -> None:
        if not self._test_probs:
            return

        probs = torch.cat(self._test_probs)
        targets = torch.cat(self._test_targets)
        rows = self.sweep_thresholds(probs, targets, self.hparams.thresholds)
        best = max(rows, key=lambda row: row["f1"])

        self.log("test/best_f1", best["f1"])
        self.log("test/best_f1_threshold", best["threshold"])
        self.log("test/precision_at_best_f1", best["precision"])
        self.log("test/recall_at_best_f1", best["recall"])

        if self.trainer is not None and self.trainer.default_root_dir:
            output_dir = Path(self.trainer.default_root_dir)
            output_dir.mkdir(parents=True, exist_ok=True)
            with (output_dir / "performance_table.csv").open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            self._write_predictions(output_dir / "test_predictions.csv", probs, targets)

    def _write_predictions(self, path: Path, probs: torch.Tensor, targets: torch.Tensor) -> None:
        """Per-clip P(gunshot), mirroring gibbonNetR's output_TrainedModel_testdata.csv.

        The test loader is unshuffled, so row i is the datamodule's i-th test sample; the
        filename is recovered from it when the datamodule exposes `samples`.
        """
        samples = getattr(getattr(self.trainer.datamodule, "data_test", None), "samples", None)
        with path.open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["file", "probability", "label"])
            for index, (probability, label) in enumerate(zip(probs.tolist(), targets.tolist())):
                name = samples[index][0].name if samples is not None and index < len(samples) else str(index)
                writer.writerow([name, f"{probability:.6f}", int(label)])

    def setup(self, stage: str) -> None:
        if self.hparams.compile and stage == "fit":
            self.net = torch.compile(self.net)

    def configure_optimizers(self) -> Dict[str, Any]:
        trainable = [parameter for parameter in self.parameters() if parameter.requires_grad]
        optimizer = self.hparams.optimizer(params=trainable)
        if self.hparams.scheduler is not None:
            # gibbonNetR drives lr_one_cycle on_batch_end, so OneCycleLR needs the total
            # step count, which is only known once the trainer is attached.
            try:
                scheduler = self.hparams.scheduler(
                    optimizer=optimizer, total_steps=int(self.trainer.estimated_stepping_batches)
                )
            except TypeError:
                scheduler = self.hparams.scheduler(optimizer=optimizer)
            return {
                "optimizer": optimizer,
                "lr_scheduler": {
                    "scheduler": scheduler,
                    "monitor": "val/loss",
                    "interval": self.hparams.scheduler_interval,
                    "frequency": 1,
                },
            }
        return {"optimizer": optimizer}


if add_safe_globals is not None:
    add_safe_globals([Vu2024LitModule])
