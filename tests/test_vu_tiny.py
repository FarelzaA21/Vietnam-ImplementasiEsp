import math
from functools import partial

import torch

from src.models.components.vu_tiny_cnn import VuTinyCNN
from src.models.vu2024_kd_module import Vu2024DistillLitModule


def make_module(alpha: float) -> Vu2024DistillLitModule:
    torch.manual_seed(0)
    return Vu2024DistillLitModule(
        net=VuTinyCNN(base_channels=8, head_channels=16, dropout=0.0).eval(),
        optimizer=partial(torch.optim.Adam, lr=1e-3),
        scheduler=None,
        alpha=alpha,
        temperature=4.0,
    )


def test_student_emits_one_logit_per_clip():
    net = VuTinyCNN().eval()
    assert net(torch.randn(3, 1, 374, 32)).shape == (3,)


def test_time_max_head_ignores_event_position():
    # Total time stride is 8 (stem + two strided blocks); compare positions with the same phase.
    net = VuTinyCNN(dropout=0.0).eval()
    early, late = torch.zeros(1, 1, 374, 32), torch.zeros(1, 1, 374, 32)
    early[..., 40:44, :] = 3.0
    late[..., 296:300, :] = 3.0
    with torch.no_grad():
        assert torch.allclose(net(early), net(late), atol=1e-5)


def test_alpha_zero_is_the_weighted_label_loss():
    module = make_module(alpha=0.0)
    x, y = torch.randn(4, 1, 374, 32), torch.tensor([1.0, 0.0, 0.0, 1.0])
    loss, _, _ = module.model_step((x, y, torch.tensor([5.0, -5.0, 5.0, -5.0])))
    logits = module(x)
    weights = torch.tensor([1.0, 0.25, 0.25, 1.0])
    expected = (torch.nn.functional.binary_cross_entropy_with_logits(logits, y, reduction="none") * weights).mean()
    assert torch.allclose(loss, expected)


def test_missing_teacher_logits_fall_back_to_labels():
    with_kd, without_kd = make_module(alpha=0.5), make_module(alpha=0.0)
    x, y = torch.randn(2, 1, 374, 32), torch.tensor([1.0, 0.0])
    no_teacher = torch.tensor([math.nan, math.nan])
    loss_kd, _, _ = with_kd.model_step((x, y, no_teacher))
    loss_plain, _, _ = without_kd.model_step((x, y, no_teacher))
    assert torch.allclose(loss_kd, loss_plain)


class FixedLogits(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.tensor([6.0, -6.0])


def test_teacher_term_changes_the_loss():
    module = make_module(alpha=0.5)
    module.net = FixedLogits()
    x, y = torch.zeros(2, 1, 374, 32), torch.tensor([1.0, 0.0])
    agree, _, _ = module.model_step((x, y, torch.tensor([8.0, -8.0])))
    disagree, _, _ = module.model_step((x, y, torch.tensor([-8.0, 8.0])))
    assert disagree > agree
