import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from src.engine.trainer import Trainer


def bare_trainer(weight):
    trainer = object.__new__(Trainer)
    trainer.cf_real_missing_kl_weight = weight
    trainer.ema_model = None
    return trainer


def test_zero_l_real_weight_skips_all_computation():
    trainer = bare_trainer(0.0)
    trainer.ema_model = object()

    def forbidden(*args, **kwargs):
        raise AssertionError("zero L_real weight must bypass this computation")

    trainer._ema_main_logits = forbidden
    trainer._compute_real_missing_cf_loss = forbidden
    raw, weighted = trainer._weighted_real_missing_cf_loss(
        {"logits": torch.ones(2, 3)},
        {"missing_types": torch.tensor([1, 2])},
    )

    assert raw.item() == 0.0
    assert weighted.item() == 0.0


def test_positive_l_real_weight_is_applied_once():
    trainer = bare_trainer(0.02)
    trainer._compute_real_missing_cf_loss = lambda *args, **kwargs: torch.tensor(2.0)
    raw, weighted = trainer._weighted_real_missing_cf_loss(
        {"logits": torch.ones(2, 3)},
        {"missing_types": torch.tensor([1, 2])},
    )

    assert raw.item() == 2.0
    assert torch.isclose(weighted, torch.tensor(0.04))
