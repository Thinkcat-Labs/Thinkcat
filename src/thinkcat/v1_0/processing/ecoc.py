"""Error-correcting output codes (ECOC) for extending 10-slot classifiers to >10 classes."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import torch
from torch import Tensor

from ..model import InferenceCache


class ECOC:
    """Multi-class ECOC wrapper for extending 10-slot classifiers beyond 10 classes."""

    def __init__(self, max_classes: int = 10) -> None:
        self.max_classes = max_classes

    def draw_codebook(
        self,
        num_classes: int,
        device: torch.device,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        rest_idx = self.max_classes - 1
        num_codes = max(
            math.ceil(num_classes / rest_idx),
            4 * math.ceil(math.log(num_classes, self.max_classes)),
        )
        num_draws = 50 if num_classes <= 200 else 1
        codebook = torch.full(
            size=(num_draws, num_codes, num_classes),
            fill_value=rest_idx,
            dtype=torch.long,
            device=device,
        )
        coverage = torch.zeros(num_draws, num_classes, device=device)
        for code in codebook.unbind(dim=1):
            priority = coverage + 0.1 * torch.rand(
                num_draws, num_classes, device=device, generator=generator
            )
            chosen = priority.argsort(dim=-1)[:, :rest_idx]
            symbols = torch.rand(
                num_draws, rest_idx, device=device, generator=generator
            ).argsort(dim=-1)
            code.scatter_(dim=-1, index=chosen, src=symbols)
            coverage.scatter_add_(
                dim=-1,
                index=chosen,
                src=torch.ones_like(chosen, dtype=coverage.dtype),
            )
        if num_draws == 1:
            return codebook[0]

        distance = torch.zeros(
            num_draws, num_classes, num_classes, dtype=torch.long, device=device
        )
        for code in codebook.unbind(dim=1):
            distance += code.unsqueeze(-1) != code.unsqueeze(-2)
        idx_device = torch.device("cpu") if device.type == "mps" else device
        rows, cols = torch.triu_indices(num_classes, num_classes, offset=1, device=idx_device)
        if idx_device != device:
            rows, cols = rows.to(device), cols.to(device)
        pairwise = distance[:, rows, cols]
        score = pairwise.amin(dim=-1) * (pairwise.size(-1) * num_codes + 1) + pairwise.sum(dim=-1)
        return codebook.index_select(0, score.argmax().view(1)).squeeze(0)

    def forward(
        self,
        model_fn: Callable[..., Tensor],
        x: Tensor,
        y: Tensor,
        *,
        num_classes: int,
        cache: InferenceCache | None = None,
        generator: torch.Generator | None = None,
        **kwargs: Any,
    ) -> Tensor:
        """Predict scores over ``num_classes`` classes using ECOC when ``num_classes > max_classes``."""
        if num_classes <= self.max_classes:
            return model_fn(x, y, cache=cache, **kwargs)[..., :num_classes]

        if cache is not None and cache.is_replaying:
            codebook: Tensor = cache["ecoc.codebook"]
            sub_cache: InferenceCache | None = cache["ecoc.model_cache"]
        else:
            codebook = self.draw_codebook(num_classes, x.device, generator)
            sub_cache = InferenceCache(recording=True) if (cache is not None and cache.is_recording) else None
            if cache is not None and cache.is_recording:
                cache["ecoc.codebook"] = codebook
                cache["ecoc.model_cache"] = sub_cache

        num_codes = codebook.size(0)
        if cache is not None and cache.is_replaying:
            y_ecoc = y.new_empty((num_codes, *y.shape))
        else:
            y_ecoc = codebook.index_select(dim=1, index=y.long().reshape(-1)).view(num_codes, *y.shape)

        # Expand x, x_preclip, categorical_mask along leading ECOC task dim
        exp_kwargs = dict(kwargs)
        if "categorical_mask" in exp_kwargs and exp_kwargs["categorical_mask"] is not None:
            cm = exp_kwargs["categorical_mask"]
            exp_kwargs["categorical_mask"] = cm.expand(num_codes, *cm.shape)
        if "x_preclip" in exp_kwargs and exp_kwargs["x_preclip"] is not None:
            px = exp_kwargs["x_preclip"]
            exp_kwargs["x_preclip"] = px.expand(num_codes, *px.shape)

        logits = model_fn(x.expand(num_codes, *x.shape), y_ecoc, cache=sub_cache, **exp_kwargs)
        index = codebook.view(num_codes, *(1,) * (logits.dim() - 2), num_classes)
        scores = logits.log_softmax(dim=-1).gather(
            dim=-1,
            index=index.expand(*logits.shape[:-1], num_classes),
        )
        active = index != self.max_classes - 1
        return scores.masked_fill(~active, 0.0).sum(dim=0) / active.sum(dim=0).clamp_min(1)
