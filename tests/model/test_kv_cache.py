"""KV-cache record/replay exact numerical parity tests for classification and regression."""

from __future__ import annotations

import torch

from thinkcat.v1_0 import InferenceCache


def _check_kv_parity(model, y_ctx: torch.Tensor) -> None:
    torch.manual_seed(123)
    r_ctx, r_qry, cols = y_ctx.shape[-1], 11, 7
    x_ctx = torch.randn(1, r_ctx, cols)
    x_qry = torch.randn(1, r_qry, cols)
    x_full = torch.cat((x_ctx, x_qry), dim=1)
    cat = torch.tensor([[False, False, True, False, False, True, False]])

    with torch.inference_mode():
        # 1. One-shot full forward (no cache)
        out_oneshot = model(x_full, y_ctx, cat, x_preclip=x_full)

        # 2. Record cache on context only, then replay on queries in 2 chunks
        cache = InferenceCache(recording=True)
        empty_out = model(x_ctx, y_ctx, cat, cache=cache, x_preclip=x_ctx)
        assert empty_out.shape[1] == 0

        cache.is_recording = False
        cache.is_replaying = True
        y_empty = y_ctx.new_empty((1, 0))
        q1 = model(x_qry[:, :5], y_empty, cat, cache=cache, x_preclip=x_qry[:, :5])
        q2 = model(x_qry[:, 5:], y_empty, cat, cache=cache, x_preclip=x_qry[:, 5:])
        out_cached = torch.cat((q1, q2), dim=1)

    max_diff = float((out_oneshot - out_cached).abs().max().item())
    assert max_diff < 1e-4, f"KV-cache replay diverged from one-shot: max_diff={max_diff}"


def test_classification_kv_cache_parity(tiny_cls_model):
    y_ctx = torch.tensor([[0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2]])
    _check_kv_parity(tiny_cls_model, y_ctx)


def test_regression_kv_cache_parity(tiny_reg_model):
    torch.manual_seed(5)
    y_ctx = torch.randn(1, 18)
    _check_kv_parity(tiny_reg_model, y_ctx)
