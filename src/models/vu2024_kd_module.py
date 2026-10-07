from __future__ import annotations

from typing import Sequence, Tuple

import torch
import torch.nn.functional as F

from src.models.vu2024_module import DEFAULT_THRESHOLDS, Vu2024LitModule

try:
    from torch.serialization import add_safe_globals
except ImportError:  # pragma: no cover - older torch versions
    add_safe_globals = None


class Vu2024DistillLitModule(Vu2024LitModule):
    """Distil the Vu et al. (2024) AlexNet into a small log-mel student.

    The loss mixes the paper's weighted BCE on the label with a soft-target term on the
    teacher's logit (Hinton et al., 2015, written for a single sigmoid output):

        loss = (1 - alpha) * BCE_w(s, y) + alpha * T^2 * BCE(sigmoid(s / T), sigmoid(t / T))

    `T` softens the teacher, which saturates on field audio; `T^2` keeps the soft term's
    gradient on the same scale as the hard term. Clips without a teacher logit (NaN in the
    manifest) contribute the hard term only. `alpha = 0` trains on labels alone, the
    no-distillation baseline. Threshold sweep, metrics and per-clip predictions are
    inherited unchanged so student and teacher are reported the same way.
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
        scheduler_interval: str = "epoch",
        alpha: float = 0.5,
        temperature: float = 4.0,
    ) -> None:
        super().__init__(
            net=net,
            optimizer=optimizer,
            scheduler=scheduler,
            compile=compile,
            num_classes=num_classes,
            noise_weight=noise_weight,
            thresholds=thresholds,
            scheduler_interval=scheduler_interval,
        )
        if not 0.0 <= alpha <= 1.0:
            raise ValueError(f"alpha must lie in [0, 1], got {alpha}")

    def model_step(
        self, batch: Tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x, y, teacher_logits = batch
        logits = self.forward(x)

        weights = torch.where(y > 0.5, torch.ones_like(y), torch.full_like(y, self.hparams.noise_weight))
        hard = (self.criterion(logits, y) * weights).mean()

        alpha, temperature = self.hparams.alpha, self.hparams.temperature
        has_teacher = torch.isfinite(teacher_logits)
        if alpha > 0.0 and bool(has_teacher.any()):
            soft_targets = torch.sigmoid(teacher_logits[has_teacher] / temperature)
            soft = F.binary_cross_entropy_with_logits(logits[has_teacher] / temperature, soft_targets)
            loss = (1.0 - alpha) * hard + alpha * temperature**2 * soft
        else:
            loss = hard
        return loss, torch.sigmoid(logits), y


if add_safe_globals is not None:
    add_safe_globals([Vu2024DistillLitModule])
