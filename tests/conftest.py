"""Shared fixtures for Thinkcat test suite."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch

from thinkcat.v1_0 import ThinkcatConfig, ThinkcatModel


def make_tiny_config(task_type: str = "classification") -> ThinkcatConfig:
    """Tiny valid ThinkcatConfig for fast deterministic unit tests on CPU or GPU."""
    return ThinkcatConfig(
        task_type=task_type,  # type: ignore[arg-type]
        size="small",
        cell_channels=32,
        num_embedding_layers=1,
        num_embedding_heads=2,
        num_inducing_points=8,
        group_size=3,
        num_frequencies=8,
        num_readout_tokens=2,
        icl_channels=64,
        num_icl_layers=2,
        num_icl_heads=4,
        num_icl_key_value_heads_for_query=None,
        use_cov2_gate=True,
        use_column_ecdf=True,
        use_log_kde_head=(task_type == "classification"),
        use_reg_kriging_head=(task_type == "regression"),
    )


@pytest.fixture(scope="session")
def tiny_cls_model() -> ThinkcatModel:
    torch.manual_seed(0)
    return ThinkcatModel(make_tiny_config("classification")).eval()


@pytest.fixture(scope="session")
def tiny_reg_model() -> ThinkcatModel:
    torch.manual_seed(0)
    return ThinkcatModel(make_tiny_config("regression")).eval()


@pytest.fixture(scope="session")
def real_cls_weights() -> Path | None:
    p = os.environ.get("THINKCAT_CLS_WEIGHTS", "").strip()
    return Path(p) if p and Path(p).is_file() else None


@pytest.fixture(scope="session")
def real_reg_weights() -> Path | None:
    p = os.environ.get("THINKCAT_REG_WEIGHTS", "").strip()
    return Path(p) if p and Path(p).is_file() else None
