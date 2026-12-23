"""Model configuration and architecture registry for Thinkcat."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal

ModelSize = Literal["small"]
TaskType = Literal["classification", "regression"]

MODEL_KWARGS: dict[str, dict[str, Any]] = {
    "small": {
        "cell_channels": 128,
        "num_embedding_layers": 4,
        "num_embedding_heads": 4,
        "num_inducing_points": 128,
        "group_size": 3,
        "num_frequencies": 32,
        "num_readout_tokens": 4,
        "icl_channels": 512,
        "num_icl_layers": 12,
        "num_icl_heads": 8,
        "num_icl_key_value_heads_for_query": None,
    },
}


@dataclass(frozen=True)
class ThinkcatConfig:
    """Architecture configuration shared across Thinkcat model sizes and tasks."""

    task_type: TaskType = "classification"
    size: ModelSize = "small"
    cell_channels: int = 128
    num_embedding_layers: int = 4
    num_embedding_heads: int = 4
    num_inducing_points: int = 128
    group_size: int = 3
    num_frequencies: int = 32
    num_readout_tokens: int = 4
    icl_channels: int = 512
    num_icl_layers: int = 12
    num_icl_heads: int = 8
    num_icl_key_value_heads_for_query: int | None = None
    use_cov2_gate: bool = True
    use_column_ecdf: bool = True
    use_log_kde_head: bool = True
    use_reg_kriging_head: bool = False
    max_num_classes: int = 10
    num_quantiles: int = 999

    @classmethod
    def from_size(
        cls,
        size: ModelSize = "small",
        task_type: TaskType = "classification",
        **overrides: Any,
    ) -> ThinkcatConfig:
        if size not in MODEL_KWARGS:
            supported = ", ".join(MODEL_KWARGS)
            raise ValueError(f"Unsupported Thinkcat size={size!r}; expected one of: {supported}")
        if task_type not in ("classification", "regression"):
            raise ValueError(f"Unsupported task_type={task_type!r}; expected 'classification' or 'regression'")
        defaults: dict[str, Any] = {
            "task_type": task_type,
            "size": size,
            **MODEL_KWARGS[size],
            "use_cov2_gate": True,
            "use_column_ecdf": True,
            "use_log_kde_head": task_type == "classification",
            "use_reg_kriging_head": task_type == "regression",
        }
        defaults.update(overrides)
        return cls(**defaults)

    def __post_init__(self) -> None:
        if self.task_type not in ("classification", "regression"):
            raise ValueError("task_type must be 'classification' or 'regression'")
        if self.size not in MODEL_KWARGS:
            raise ValueError(f"size must be one of {tuple(MODEL_KWARGS)}")
        int_fields = (
            "cell_channels",
            "num_embedding_layers",
            "num_embedding_heads",
            "num_inducing_points",
            "group_size",
            "num_frequencies",
            "num_readout_tokens",
            "icl_channels",
            "num_icl_layers",
            "num_icl_heads",
        )
        for name in int_fields:
            val = getattr(self, name)
            if type(val) is not int or val < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.cell_channels % (2 * self.num_embedding_heads):
            raise ValueError("cell_channels must be divisible by twice num_embedding_heads")
        if self.icl_channels % self.num_icl_heads:
            raise ValueError("icl_channels must be divisible by num_icl_heads")
        kv = self.num_icl_key_value_heads_for_query
        if kv is not None and (type(kv) is not int or kv < 1 or self.num_icl_heads % kv):
            raise ValueError("num_icl_key_value_heads_for_query must be a positive divisor of num_icl_heads")
        if type(self.max_num_classes) is not int or self.max_num_classes < 2:
            raise ValueError("max_num_classes must be an integer >= 2")
        if type(self.num_quantiles) is not int or self.num_quantiles < 3:
            raise ValueError("num_quantiles must be an integer >= 3")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
