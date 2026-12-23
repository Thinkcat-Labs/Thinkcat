"""ThinkcatModel configuration, parameter counts, and edge-case shape tests."""

from __future__ import annotations

import pytest
import torch

from thinkcat.v1_0 import MODEL_KWARGS, ThinkcatConfig, ThinkcatModel


@pytest.mark.parametrize("size,lo_m,hi_m", [("small", 27.0, 29.5)])
@pytest.mark.parametrize("task_type", ["classification", "regression"])
def test_size_configs_and_param_counts(size, lo_m, hi_m, task_type):
    cfg = ThinkcatConfig.from_size(size=size, task_type=task_type)
    with torch.device("meta"):
        model = ThinkcatModel(cfg)
    params_m = sum(p.numel() for p in model.parameters()) / 1e6
    assert lo_m <= params_m <= hi_m, f"{size}/{task_type} params_m={params_m:.2f}M outside [{lo_m}, {hi_m}]"


def test_zero_query_and_oneshot_class_stability(tiny_cls_model, tiny_reg_model):
    torch.manual_seed(0)
    x = torch.randn(1, 16, 5)
    cat = torch.zeros(1, 5, dtype=torch.bool)

    # Classification: 1-shot class (class 2 appears once) + 0 query rows
    y_cls = torch.tensor([[0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 0, 1]])
    out = tiny_cls_model(x, y_cls, cat, x_preclip=x)
    assert out.shape == (1, 4, 10) and torch.isfinite(out).all()

    out_empty = tiny_cls_model(x[:, :12], y_cls, cat, x_preclip=x[:, :12])
    assert out_empty.shape == (1, 0, 10)

    # Regression
    y_reg = torch.randn(1, 12)
    out_r = tiny_reg_model(x, y_reg, cat, x_preclip=x)
    assert out_r.shape == (1, 4, 999) and torch.isfinite(out_r).all()


def test_unknown_size_raises():
    assert set(MODEL_KWARGS) == {"small"}
    for bad_size in ("medium", "large", "giant"):
        with pytest.raises(ValueError, match="Unsupported Thinkcat size"):
            ThinkcatConfig.from_size(size=bad_size)  # type: ignore[arg-type]
