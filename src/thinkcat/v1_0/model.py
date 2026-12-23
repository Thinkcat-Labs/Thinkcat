"""Thinkcat v1.0 neural network architecture (blocks, tokenization/ECDF/Cov2Gate, readout heads, and KV-cached backbone)."""

from __future__ import annotations

import math
import os
from contextlib import nullcontext
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from .config import ThinkcatConfig


def _disable_autocast(device: torch.device):
    """Disable AMP autocast on CUDA/CPU; no-op on MPS/other backends (avoids PyTorch 2.4 MPS errors)."""
    if device.type in ("cuda", "cpu"):
        return torch.amp.autocast(device_type=device.type, enabled=False)
    return nullcontext()

# =============================================================================
# 1. Core Attention & Transformer Blocks
# =============================================================================

_CUDA_SDPA_MAX_BATCH = 65_535


def _sdpa_max_batch(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    attn_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Chunk flattened batch dimension at 65,535 to stay within CUDA SDPA grid limits."""
    if q.ndim < 4 or q.shape[0] <= _CUDA_SDPA_MAX_BATCH:
        return F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
    outs = []
    for start in range(0, q.shape[0], _CUDA_SDPA_MAX_BATCH):
        end = start + _CUDA_SDPA_MAX_BATCH
        cq = q[start:end]
        ck = k if k.shape[0] == 1 else k[start:end]
        cv = v if v.shape[0] == 1 else v[start:end]
        cm = (
            None
            if attn_mask is None
            else (attn_mask if attn_mask.shape[0] == 1 else attn_mask[start:end])
        )
        outs.append(F.scaled_dot_product_attention(cq, ck, cv, attn_mask=cm))
    return torch.cat(outs, dim=0)


class _FusedRMSNorm(nn.RMSNorm):
    """RMSNorm aligning weight dtype to input during inference for fused CUDA kernel dispatch."""

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        weight = self.weight
        if not torch.is_grad_enabled() and weight is not None and weight.dtype != input.dtype:
            weight = weight.to(input.dtype)
        return F.rms_norm(input, self.normalized_shape, weight, self.eps)


class AffineLabelEmbedding(nn.Embedding):
    """Lookup equivalent to applying a biased linear layer to one-hot class labels."""

    def __init__(self, num_classes: int, width: int) -> None:
        super().__init__(num_classes, width)
        bound = self.num_embeddings**-0.5
        nn.init.uniform_(self.weight, -bound, bound)
        self.bias = nn.Parameter(torch.empty(self.embedding_dim))
        nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, labels: torch.Tensor) -> torch.Tensor:
        return super().forward(labels) + self.bias


class TransformerBlock(nn.Module):
    """Pre-norm attention block with Q/K RMSNorm, optional RoPE, and log query scaling."""

    def __init__(
        self,
        channels: int,
        heads: int,
        scaling: str | None = None,
        rotary: bool = False,
    ) -> None:
        super().__init__()
        self.heads = heads
        self.head_dim = channels // heads
        self.scaling = scaling
        self.query_norm = _FusedRMSNorm(channels)
        self.key_value_norm = _FusedRMSNorm(channels)
        self.qkv = nn.Linear(channels, 3 * channels)
        self.q_norm = _FusedRMSNorm(self.head_dim, eps=1e-6, elementwise_affine=False)
        self.k_norm = _FusedRMSNorm(self.head_dim, eps=1e-6, elementwise_affine=False)
        self.out = nn.Linear(channels, channels)
        self.mlp = nn.Sequential(
            _FusedRMSNorm(channels),
            nn.Linear(channels, 2 * channels),
            nn.GELU(),
            nn.Linear(2 * channels, channels),
        )
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)
        if scaling is not None:
            self.head_scale = nn.Parameter(torch.rand(heads))
        if scaling == "gated":
            self.gate = nn.Sequential(
                nn.Linear(self.head_dim, 64),
                nn.GELU(),
                nn.Linear(64, self.head_dim),
            )
            nn.init.zeros_(self.gate[-1].weight)
            nn.init.zeros_(self.gate[-1].bias)
        frequency = 1.0 / (100_000 ** (torch.arange(0, self.head_dim, 2).float() / self.head_dim))
        self.register_buffer("rotary_frequency", frequency if rotary else None)

    def _rotate(self, x: torch.Tensor) -> torch.Tensor:
        if self.rotary_frequency is None:
            return x
        positions = torch.arange(x.shape[-3], device=x.device, dtype=torch.float32)
        angles = positions[:, None] * self.rotary_frequency
        cos, sin = angles.cos()[:, None].to(x.dtype), angles.sin()[:, None].to(x.dtype)
        first, second = x.chunk(2, dim=-1)
        return torch.cat((first * cos - second * sin, second * cos + first * sin), dim=-1)

    def forward(
        self,
        query: torch.Tensor,
        key_value: torch.Tensor,
        lengths: torch.Tensor,
        query_kv_heads: int | None = None,
    ) -> torch.Tensor:
        channels = query.shape[-1]
        q_in = self.query_norm(query)
        q = F.linear(q_in, self.qkv.weight[:channels], self.qkv.bias[:channels])
        kv = F.linear(
            self.key_value_norm(key_value),
            self.qkv.weight[channels:],
            self.qkv.bias[channels:],
        )
        k, v = kv.chunk(2, dim=-1)
        q = self.q_norm(self._rotate(q.unflatten(-1, (self.heads, self.head_dim))))
        k = self.k_norm(self._rotate(k.unflatten(-1, (self.heads, self.head_dim))))
        v = v.unflatten(-1, (self.heads, self.head_dim))
        if self.scaling is not None:
            scale = lengths.float().clamp_min(1).log().to(q.dtype)
            scaled = q * scale[..., None, None, None] * self.head_scale.to(q.dtype)[:, None]
            if self.scaling == "gated":
                scaled = scaled * (1 + self.gate(q).tanh())
            q = scaled
        if query_kv_heads is not None:
            repeats = self.heads // query_kv_heads
            k = k[..., :query_kv_heads, :].repeat_interleave(repeats, dim=-2)
            v = v[..., :query_kv_heads, :].repeat_interleave(repeats, dim=-2)
        q, k, v = (tensor.transpose(-3, -2) for tensor in (q, k, v))
        groups = torch.broadcast_shapes(*(tensor.shape[:-3] for tensor in (q, k, v)))
        packed = [
            tensor.expand(*groups, *tensor.shape[-3:]).flatten(0, len(groups) - 1)
            for tensor in (q, k, v)
        ]
        attended = _sdpa_max_batch(packed[0], packed[1], packed[2])
        attended = attended.reshape(*groups, *attended.shape[-3:])
        attended = attended.transpose(-3, -2).flatten(-2)
        hidden = query + self.out(attended)
        return hidden + self.mlp(hidden)

    def project_kv(self, key_value: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        channels = key_value.shape[-1]
        kv = F.linear(
            self.key_value_norm(key_value),
            self.qkv.weight[channels:],
            self.qkv.bias[channels:],
        )
        k, v = kv.chunk(2, dim=-1)
        k = self.k_norm(self._rotate(k.unflatten(-1, (self.heads, self.head_dim))))
        v = v.unflatten(-1, (self.heads, self.head_dim))
        return k.contiguous(), v.contiguous()

    def forward_cached_kv(
        self,
        query: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        context_length: int,
        query_kv_heads: int | None = None,
    ) -> torch.Tensor:
        channels = query.shape[-1]
        q_in = self.query_norm(query)
        q = F.linear(q_in, self.qkv.weight[:channels], self.qkv.bias[:channels])
        q = self.q_norm(self._rotate(q.unflatten(-1, (self.heads, self.head_dim))))
        if self.scaling is not None:
            scale = (
                torch.tensor(context_length, device=q.device, dtype=torch.float32)
                .clamp_min(1)
                .log()
                .to(q.dtype)
            )
            scaled = q * scale * self.head_scale.to(q.dtype)[:, None]
            if self.scaling == "gated":
                scaled = scaled * (1 + self.gate(q).tanh())
            q = scaled
        if query_kv_heads is not None:
            repeats = self.heads // query_kv_heads
            k_head = k if k.shape[-2] == query_kv_heads else k[..., :query_kv_heads, :]
            v_head = v if v.shape[-2] == query_kv_heads else v[..., :query_kv_heads, :]
            k = k_head.repeat_interleave(repeats, dim=-2)
            v = v_head.repeat_interleave(repeats, dim=-2)
        q, k, v = (tensor.transpose(-3, -2) for tensor in (q, k, v))
        if max(tensor.ndim for tensor in (q, k, v)) <= 4:
            attended = _sdpa_max_batch(q, k, v)
        else:
            groups = torch.broadcast_shapes(*(tensor.shape[:-3] for tensor in (q, k, v)))
            packed = [
                tensor.expand(*groups, *tensor.shape[-3:]).flatten(0, len(groups) - 1)
                for tensor in (q, k, v)
            ]
            attended = _sdpa_max_batch(packed[0], packed[1], packed[2])
            attended = attended.reshape(*groups, *attended.shape[-3:])
        attended = attended.transpose(-3, -2).flatten(-2)
        hidden = query + self.out(attended)
        return hidden + self.mlp(hidden)


class ColumnBlock(nn.Module):
    """Induced set attention block across rows for each feature column.

    Two-stage KV-cache module: :class:`ThinkcatModel` invokes ``inducing`` once on context
    rows (caching ``output.project_kv`` projections) and replays ``output.forward_cached_kv``
    on full or row-chunked tensors.
    """

    def __init__(self, config) -> None:
        super().__init__()
        width, heads = config.cell_channels, config.num_embedding_heads
        self.inducing_points = nn.Parameter(torch.empty(config.num_inducing_points, width))
        nn.init.trunc_normal_(self.inducing_points, std=0.02)
        self.inducing = TransformerBlock(width, heads, scaling="log")
        self.output = TransformerBlock(width, heads)


# =============================================================================
# 2. Cell Tokenization, Midrank ECDF Metadata & Target-Conditioned Cov2Gate
# =============================================================================

class CellEmbedding(nn.Module):
    """Grouped Fourier cell embedding for numerical, categorical, and missing values."""

    def __init__(self, config) -> None:
        super().__init__()
        self.group_size = config.group_size
        self.num_freq = nn.Parameter(torch.randn(config.group_size, config.num_frequencies))
        self.cat_freq = nn.Parameter(torch.randn(config.group_size, config.num_frequencies))
        self.num_lin = nn.Linear(2 * config.num_frequencies, config.cell_channels)
        self.cat_lin = nn.Linear(2 * config.num_frequencies, config.cell_channels)
        self.nan_lin = nn.Linear(config.group_size, config.cell_channels, bias=False)

    def _forward_chunk(
        self,
        x: torch.Tensor,
        cat_mask: torch.Tensor,
        mean: torch.Tensor,
    ) -> torch.Tensor:
        batch, rows, columns = x.shape
        missing = x.isnan()
        x = torch.where(missing, mean.to(x.dtype), x)
        index = torch.arange(columns, device=x.device)[:, None]
        shifts = 2 ** torch.arange(self.group_size, device=x.device) - 1
        index = ((index + shifts) % columns)[None, :, :]
        row_index = index.flatten(1)[:, None].expand(batch, rows, -1)
        grouped = x.gather(-1, row_index).unflatten(-1, (columns, self.group_size))
        missing = missing.gather(-1, row_index).unflatten(-1, (columns, self.group_size))
        categorical = cat_mask.gather(-1, index.expand(batch, -1, -1).flatten(1)).unflatten(
            -1, (columns, self.group_size)
        )[:, None, ..., None]
        frequency = torch.where(categorical, self.cat_freq.float(), self.num_freq.float())
        phase = grouped.float()[..., None] * frequency
        fourier = torch.cat((phase.sin(), phase.cos()), dim=-1)
        numeric = self.num_lin(fourier.to(self.num_lin.weight.dtype))
        category = self.cat_lin(fourier.to(self.cat_lin.weight.dtype))
        out = torch.where(categorical, category, numeric).sum(-2) + self.nan_lin(
            missing.to(self.nan_lin.weight.dtype)
        )
        if not torch.is_grad_enabled() and x.device.type == "cuda" and torch.is_autocast_enabled("cuda"):
            out = out.to(torch.get_autocast_dtype("cuda"))
        return out

    def forward(
        self,
        x: torch.Tensor,
        cat_mask: torch.Tensor,
        mean: torch.Tensor,
    ) -> torch.Tensor:
        batch, rows, columns = x.shape
        row_step = max(512, min(16_384, 1_048_576 // max(1, batch * max(1, columns))))
        if torch.is_grad_enabled() or rows <= row_step:
            return self._forward_chunk(x, cat_mask, mean)
        out_dtype = (
            torch.get_autocast_dtype(x.device.type)
            if x.device.type in ("cuda", "cpu") and torch.is_autocast_enabled(x.device.type)
            else self.num_lin.weight.dtype
        )
        out = torch.empty(
            (batch, rows, columns, self.num_lin.out_features),
            device=x.device,
            dtype=out_dtype,
        )
        for s in range(0, rows, row_step):
            e = min(rows, s + row_step)
            out[:, s:e] = self._forward_chunk(x[:, s:e], cat_mask, mean).to(out_dtype)
        return out


@torch.no_grad()
def _ecdf_reference(
    x: torch.Tensor,
    context_sizes: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    in_context = torch.arange(x.size(1), device=x.device) < context_sizes[:, None]
    valid = in_context[..., None] & x.isfinite()
    values = x.float().masked_fill(~valid, float("inf")).transpose(1, 2).contiguous()
    sorted_values = values.sort(dim=-1).values
    counts = valid.sum(dim=1, dtype=torch.int32)[..., None]
    largest = sorted_values.gather(-1, (counts.long() - 1).clamp_min(0))
    return sorted_values, counts, largest


@torch.no_grad()
def _impute_ecdf_values(x: torch.Tensor, mean: torch.Tensor) -> torch.Tensor:
    values = x.float()
    return torch.where(values.isfinite(), values, mean)


@torch.no_grad()
def _ecdf_metadata(
    x: torch.Tensor,
    reference: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
) -> torch.Tensor:
    sorted_values, counts, largest = reference
    values = x.float().transpose(1, 2).contiguous()
    valid = values.isfinite() & (counts > 0)
    capped = torch.minimum(torch.maximum(values, sorted_values[..., :1]), largest)
    capped = torch.where(valid, capped, torch.zeros_like(capped))
    left = torch.searchsorted(sorted_values, capped, out_int32=True)
    right = torch.searchsorted(sorted_values, capped, right=True, out_int32=True)
    centered = 0.5 * (left + right) / counts.clamp_min(1) - 0.5
    return centered.masked_fill(~valid, 0).transpose(1, 2)


def _ecdf_fourier(centered_rank: torch.Tensor) -> torch.Tensor:
    frequencies = math.pi * torch.arange(1, 5, device=centered_rank.device)
    phase = (centered_rank + 0.5).unsqueeze(-1) * frequencies
    return torch.cat((phase.sin(), phase.cos()), dim=-1).flatten(-2)


class FP32RankLinear(nn.Linear):
    """Linear projection executed in FP32 to preserve fine rank precision under FP16/BF16."""

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        with _disable_autocast(features.device):
            return F.linear(features.float(), self.weight.float())


class ColumnECDFMetadata(nn.Module):
    """Context-only per-value midrank ECDF + 4-harmonic half-period sin/cos residual."""

    def __init__(self, config) -> None:
        super().__init__()
        self.group_size = config.group_size
        self.rank = FP32RankLinear(8 * self.group_size, config.cell_channels, bias=False)
        nn.init.zeros_(self.rank.weight)

    @torch.no_grad()
    def fit(
        self,
        values: torch.Tensor,
        lengths: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        v = values.float()
        in_context = torch.arange(v.size(1), device=v.device)[None, :] < lengths[:, None]
        observed = v.isfinite() & in_context[..., None]
        mean = v.masked_fill(~observed, 0.0).sum(dim=1, keepdim=True)
        mean = mean / observed.sum(dim=1, keepdim=True).clamp_min(1)
        ordered, count, largest = _ecdf_reference(_impute_ecdf_values(v, mean), lengths)
        return mean, ordered, count, largest

    def forward(
        self,
        cells: torch.Tensor,
        values: torch.Tensor,
        num_features: torch.Tensor,
        state: tuple[torch.Tensor, ...],
    ) -> torch.Tensor:
        mean, ordered, count, largest = state
        batch, rows, columns = values.shape
        ranks = _ecdf_metadata(_impute_ecdf_values(values, mean), (ordered, count, largest))
        pos = torch.arange(columns, device=values.device)[:, None]
        shift = 2 ** torch.arange(self.group_size, device=values.device) - 1
        group = (pos + shift) % num_features[:, None, None]
        index = group.flatten(1)[:, None].expand(batch, rows, -1)
        ranks = ranks.gather(-1, index).unflatten(-1, (columns, self.group_size))
        output = cells.float() + self.rank(_ecdf_fourier(ranks))
        return output.to(cells.dtype)


class ClassificationCov2Gate(nn.Module):
    """Class-permutation-equivariant 1st + 2nd-order Gram ANOVA column gate for classification.

    Two-stage KV-cache module: ``compute_gate`` runs once on context rows and its output is
    cached, while ``apply_gate`` is replayed on context/query chunks.
    """

    def __init__(self, channels: int, num_slots: int = 10, low_rank: int = 2) -> None:
        super().__init__()
        self.channels = channels
        self.num_slots = num_slots
        self.low_rank = low_rank
        self.z_proj = nn.Linear(channels, low_rank, bias=False)
        self.norm1 = _FusedRMSNorm(channels)
        self.proj_in = nn.Linear(channels + 4, 64)
        self.act = nn.GELU()
        self.proj_out = nn.Linear(64, 2 * channels)
        nn.init.zeros_(self.proj_out.weight)
        nn.init.zeros_(self.proj_out.bias)

    def compute_gate(
        self,
        cells_ctx: torch.Tensor,
        y_ctx: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch, r_ctx, cols, dim = cells_ctx.shape
        if r_ctx > 1024:
            idx_sub = torch.linspace(0, r_ctx - 1, 1024, device=cells_ctx.device).long()
            cells_ctx = cells_ctx[:, idx_sub]
            y_ctx = y_ctx[:, idx_sub]
            r_ctx = 1024

        z_raw = self.z_proj(cells_ctx)
        with _disable_autocast(cells_ctx.device):
            u = F.rms_norm(cells_ctx.float(), (dim,), eps=1e-6)
            oh = F.one_hot(y_ctx.long().clamp(0, self.num_slots - 1), num_classes=self.num_slots).float()
            counts = oh.sum(dim=1)
            n_tot = counts.sum(dim=-1).clamp(min=1.0)
            sums = torch.bmm(oh.transpose(1, 2), u.reshape(batch, r_ctx, cols * dim)).reshape(
                batch, self.num_slots, cols, dim
            )
            mu_k = sums / counts.clamp(min=1.0)[:, :, None, None]
            mu_all = u.sum(dim=1, keepdim=True) / n_tot[:, None, None, None]
            pi_k = counts / n_tot[:, None]
            between_var1 = (pi_k[:, :, None, None] * (mu_k - mu_all).square()).sum(dim=1)
            sig1 = (between_var1 + 1e-8).sqrt() - 1e-4

            z = F.rms_norm(z_raw.float(), (self.low_rank,), eps=1e-6)
            z = z - z.sum(dim=1, keepdim=True) / n_tot[:, None, None, None]

            z_crr = z.permute(0, 2, 1, 3).reshape(batch, cols, r_ctx * self.low_rank)
            sqrt_o = (oh / counts.clamp(min=1.0).unsqueeze(1).sqrt()).permute(0, 2, 1)
            eff_c = max(1.0, float(cols - 1))

            if cols <= 1024:
                m_all = torch.bmm(z_crr, z_crr.transpose(1, 2)) / n_tot[:, None, None]
                z_bk = (
                    (z.unsqueeze(1) * sqrt_o[:, :, :, None, None])
                    .permute(0, 1, 3, 2, 4)
                    .reshape(batch * self.num_slots, cols, r_ctx * self.low_rank)
                )
                m_k = torch.bmm(z_bk, z_bk.transpose(1, 2)).reshape(batch, self.num_slots, cols, cols)
                v2 = (pi_k[:, :, None, None] * (m_k - m_all.unsqueeze(1)).square()).sum(dim=1)
                diag_v2 = torch.diagonal(v2, dim1=-2, dim2=-1)
                diag_idx = torch.arange(cols, device=v2.device)
                eye = (diag_idx[:, None] == diag_idx[None, :]).unsqueeze(0)
                off_v2 = v2.masked_fill(eye, 0.0)
                mean_off = off_v2.sum(dim=-1) / eff_c
                max_off = off_v2.max(dim=-1).values
            else:
                chunk_c = 512
                active_ks = [k for k in range(self.num_slots) if bool((pi_k[:, k] > 0).any())]
                z_k_list = [
                    (z * sqrt_o[:, k, :, None, None])
                    .permute(0, 2, 1, 3)
                    .reshape(batch, cols, r_ctx * self.low_rank)
                    for k in active_ks
                ]
                z_crr_t = z_crr.transpose(1, 2)
                z_k_t_list = [zk.transpose(1, 2) for zk in z_k_list]
                diag_v2 = z.new_zeros((batch, cols), dtype=torch.float32)
                mean_off = z.new_zeros((batch, cols), dtype=torch.float32)
                max_off = z.new_zeros((batch, cols), dtype=torch.float32)
                for i0 in range(0, cols, chunk_c):
                    i1 = min(cols, i0 + chunk_c)
                    cs = i1 - i0
                    m_all_c = torch.bmm(z_crr[:, i0:i1], z_crr_t) / n_tot[:, None, None]
                    v2_c = z.new_zeros((batch, cs, cols), dtype=torch.float32)
                    for k, zk, zk_t in zip(active_ks, z_k_list, z_k_t_list, strict=True):
                        m_k_c = torch.bmm(zk[:, i0:i1], zk_t)
                        v2_c.add_(pi_k[:, k, None, None] * (m_k_c - m_all_c).square())
                    row_idx = torch.arange(cs, device=v2_c.device)
                    col_idx = torch.arange(i0, i1, device=v2_c.device)
                    diag_v2[:, i0:i1] = v2_c[:, row_idx, col_idx]
                    v2_c[:, row_idx, col_idx] = 0.0
                    mean_off[:, i0:i1] = v2_c.sum(dim=-1) / eff_c
                    max_off[:, i0:i1] = v2_c.max(dim=-1).values

            c_ratio = (math.log1p(cols) / n_tot.unsqueeze(-1)).sqrt()
            sig2 = torch.stack(
                (
                    (diag_v2 + 1e-8).sqrt() - 1e-4,
                    (mean_off + 1e-8).sqrt() - 1e-4,
                    (max_off + 1e-8).sqrt() - 1e-4,
                    c_ratio.expand(batch, cols),
                ),
                dim=-1,
            )
        feat = torch.cat((self.norm1(sig1.to(cells_ctx.dtype)), sig2.to(cells_ctx.dtype)), dim=-1)
        gate_raw = self.proj_out(self.act(self.proj_in(feat)))
        scale, shift = gate_raw.chunk(2, dim=-1)
        return scale[:, None, :, :], shift[:, None, :, :]

    @staticmethod
    def apply_gate(cells: torch.Tensor, gate: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        scale, shift = gate
        if not torch.is_grad_enabled():
            cells.mul_(1.0 + scale.to(cells.dtype).tanh()).add_(shift.to(cells.dtype))
            return cells
        return cells * (1.0 + scale.to(cells.dtype).tanh()) + shift.to(cells.dtype)


class RegressionCov2Gate(nn.Module):
    """Continuous-target 1st + 2nd-order soft-quartile Gram ANOVA + correlation column gate.

    Two-stage KV-cache module: ``compute_gate`` runs once on context rows and its output is
    cached, while ``apply_gate`` is replayed on context/query chunks.
    """

    def __init__(self, channels: int, num_bins: int = 4, low_rank: int = 2) -> None:
        super().__init__()
        self.channels = channels
        self.num_bins = num_bins
        self.low_rank = low_rank
        self.z_proj = nn.Linear(channels, low_rank, bias=False)
        self.norm1 = _FusedRMSNorm(channels)
        self.proj_in = nn.Linear(channels + 6, 64)
        self.act = nn.GELU()
        self.proj_out = nn.Linear(64, 2 * channels)
        nn.init.zeros_(self.proj_out.weight)
        nn.init.zeros_(self.proj_out.bias)
        self.register_buffer("bin_centers", torch.linspace(-1.2, 1.2, steps=num_bins, dtype=torch.float32))

    def compute_gate(
        self,
        cells_ctx: torch.Tensor,
        y_ctx: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch, r_ctx, cols, dim = cells_ctx.shape
        if r_ctx > 1024:
            idx_sub = torch.linspace(0, r_ctx - 1, 1024, device=cells_ctx.device).long()
            cells_ctx = cells_ctx[:, idx_sub]
            y_ctx = y_ctx[:, idx_sub]
            r_ctx = 1024

        z_raw = self.z_proj(cells_ctx)
        with _disable_autocast(cells_ctx.device):
            u = F.rms_norm(cells_ctx.float(), (dim,), eps=1e-6)
            y_f = y_ctx.float().nan_to_num(0.0).clamp(-10.0, 10.0)
            n_tot = max(1.0, float(r_ctx))
            y_mean = y_f.sum(dim=1, keepdim=True) / n_tot
            y_var = (y_f - y_mean).square().sum(dim=1, keepdim=True) / n_tot
            y_std = ((y_f - y_mean) / (y_var.sqrt() + 1e-4)).clamp(-5.0, 5.0)

            dist2 = (y_std.unsqueeze(-1) - self.bin_centers[None, None, :]).square()
            oh = torch.softmax(-dist2 / 0.8, dim=-1)

            counts = oh.sum(dim=1)
            sums = torch.bmm(oh.transpose(1, 2), u.reshape(batch, r_ctx, cols * dim)).reshape(
                batch, self.num_bins, cols, dim
            )
            mu_k = sums / counts.clamp(min=1.0)[:, :, None, None]
            mu_all = u.sum(dim=1, keepdim=True) / n_tot
            pi_k = counts / n_tot
            between_var1 = (pi_k[:, :, None, None] * (mu_k - mu_all).square()).sum(dim=1)
            sig1 = (between_var1 + 1e-8).sqrt() - 1e-4

            y1 = y_std
            y2_raw = (y_std.square() - 1.0).clamp(-5.0, 5.0)
            y2_mean = y2_raw.sum(dim=1, keepdim=True) / n_tot
            y2_var = (y2_raw - y2_mean).square().sum(dim=1, keepdim=True) / n_tot
            y2 = ((y2_raw - y2_mean) / (y2_var.sqrt() + 1e-4)).clamp(-5.0, 5.0)

            u_centered = u - mu_all
            basis = torch.stack((y1, y2), dim=1) / n_tot
            corr_cd = torch.bmm(basis, u_centered.reshape(batch, r_ctx, cols * dim)).reshape(
                batch, 2, cols, dim
            )
            lin_corr = corr_cd[:, 0].square().mean(dim=-1).add(1e-8).sqrt() - 1e-4
            quad_corr = corr_cd[:, 1].square().mean(dim=-1).add(1e-8).sqrt() - 1e-4

            z = F.rms_norm(z_raw.float(), (self.low_rank,), eps=1e-6)
            z = z - z.sum(dim=1, keepdim=True) / n_tot

            z_crr = z.permute(0, 2, 1, 3).reshape(batch, cols, r_ctx * self.low_rank)
            sqrt_o = (oh / counts.clamp(min=1.0).unsqueeze(1).sqrt()).permute(0, 2, 1)
            eff_c = max(1.0, float(cols - 1))

            if cols <= 1024:
                m_all = torch.bmm(z_crr, z_crr.transpose(1, 2)) / n_tot
                z_bk = (
                    (z.unsqueeze(1) * sqrt_o[:, :, :, None, None])
                    .permute(0, 1, 3, 2, 4)
                    .reshape(batch * self.num_bins, cols, r_ctx * self.low_rank)
                )
                m_k = torch.bmm(z_bk, z_bk.transpose(1, 2)).reshape(batch, self.num_bins, cols, cols)
                v2 = (pi_k[:, :, None, None] * (m_k - m_all.unsqueeze(1)).square()).sum(dim=1)
                diag_v2 = torch.diagonal(v2, dim1=-2, dim2=-1)
                diag_idx = torch.arange(cols, device=v2.device)
                eye = (diag_idx[:, None] == diag_idx[None, :]).unsqueeze(0)
                off_v2 = v2.masked_fill(eye, 0.0)
                mean_off = off_v2.sum(dim=-1) / eff_c
                max_off = off_v2.max(dim=-1).values
            else:
                chunk_c = 512
                z_k_list = [
                    (z * sqrt_o[:, k, :, None, None])
                    .permute(0, 2, 1, 3)
                    .reshape(batch, cols, r_ctx * self.low_rank)
                    for k in range(self.num_bins)
                ]
                z_crr_t = z_crr.transpose(1, 2)
                z_k_t_list = [zk.transpose(1, 2) for zk in z_k_list]
                diag_v2 = z.new_zeros((batch, cols), dtype=torch.float32)
                mean_off = z.new_zeros((batch, cols), dtype=torch.float32)
                max_off = z.new_zeros((batch, cols), dtype=torch.float32)
                for i0 in range(0, cols, chunk_c):
                    i1 = min(cols, i0 + chunk_c)
                    cs = i1 - i0
                    m_all_c = torch.bmm(z_crr[:, i0:i1], z_crr_t) / n_tot
                    v2_c = z.new_zeros((batch, cs, cols), dtype=torch.float32)
                    for k, (zk, zk_t) in enumerate(zip(z_k_list, z_k_t_list, strict=True)):
                        m_k_c = torch.bmm(zk[:, i0:i1], zk_t)
                        v2_c.add_(pi_k[:, k, None, None] * (m_k_c - m_all_c).square())
                    row_idx = torch.arange(cs, device=v2_c.device)
                    col_idx = torch.arange(i0, i1, device=v2_c.device)
                    diag_v2[:, i0:i1] = v2_c[:, row_idx, col_idx]
                    v2_c[:, row_idx, col_idx] = 0.0
                    mean_off[:, i0:i1] = v2_c.sum(dim=-1) / eff_c
                    max_off[:, i0:i1] = v2_c.max(dim=-1).values

            c_ratio = torch.full(
                (batch, cols), math.sqrt(math.log1p(cols) / n_tot), device=cells_ctx.device, dtype=torch.float32
            )
            sig2 = torch.stack(
                (
                    (diag_v2 + 1e-8).sqrt() - 1e-4,
                    (mean_off + 1e-8).sqrt() - 1e-4,
                    (max_off + 1e-8).sqrt() - 1e-4,
                    lin_corr.clamp(0.0, 10.0),
                    quad_corr.clamp(0.0, 10.0),
                    c_ratio,
                ),
                dim=-1,
            )
        feat = torch.cat((self.norm1(sig1.to(cells_ctx.dtype)), sig2.to(cells_ctx.dtype)), dim=-1)
        gate_raw = self.proj_out(self.act(self.proj_in(feat)))
        scale, shift = gate_raw.chunk(2, dim=-1)
        return scale[:, None, :, :], shift[:, None, :, :]

    @staticmethod
    def apply_gate(cells: torch.Tensor, gate: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        scale, shift = gate
        if not torch.is_grad_enabled():
            cells.mul_(1.0 + scale.to(cells.dtype).tanh()).add_(shift.to(cells.dtype))
            return cells
        return cells * (1.0 + scale.to(cells.dtype).tanh()) + shift.to(cells.dtype)


# =============================================================================
# 3. Multi-Scale Readout Heads (Log-KDE Classification & Kriging Regression)
# =============================================================================

def _compute_dirichlet_prior_delta(
    counts: torch.Tensor,
    pres_f: torch.Tensor,
    prior_a0: torch.Tensor,
    prior_a1: torch.Tensor,
    prior_mlp: nn.Module,
) -> tuple[torch.Tensor, torch.Tensor]:
    n_tot = counts.sum(dim=-1, keepdim=True).clamp_min(1.0)
    k_active = pres_f.sum(dim=-1, keepdim=True).clamp_min(2.0)
    log_n = torch.log1p(n_tot) / 8.0
    log_cnt = (torch.log1p(counts) / 8.0) * pres_f

    alpha_n = F.softplus(prior_a0.float() + prior_a1.float() * log_n).clamp(1e-3, 10.0)
    pi_hat = ((counts + alpha_n) * pres_f) / (n_tot + k_active * alpha_n)
    log_pi = torch.log(pi_hat.clamp_min(1e-8)) * pres_f
    mean_log_pi = (log_pi * pres_f).sum(dim=-1, keepdim=True) / pres_f.sum(
        dim=-1, keepdim=True
    ).clamp_min(1.0)
    log_pi_centered = ((log_pi - mean_log_pi) * pres_f).clamp(-10.0, 10.0)

    probs_emp = (counts / n_tot) * pres_f
    ent = -(probs_emp.clamp_min(1e-8) * probs_emp.clamp_min(1e-8).log() * pres_f).sum(
        dim=-1, keepdim=True
    )
    norm_ent = ent / k_active.log()
    max_pi = probs_emp.max(dim=-1, keepdim=True).values
    prior_ctx = torch.cat((log_n, norm_ent, max_pi), dim=-1)

    gamma_raw = prior_mlp(prior_ctx.to(prior_mlp[0].weight.dtype))
    gamma_prior = 1.5 * torch.sigmoid(gamma_raw.float())
    delta_prior = (gamma_prior * log_pi_centered) * pres_f
    return delta_prior, log_cnt


class MultiScaleLogKDEHead(nn.Module):
    """Multi-scale class-conditional Log-KDE readout head with decoupled Dirichlet log-prior.

    Two-stage KV-cache module: ``build_state`` summarizes context rows once for caching,
    and ``score_with_state`` scores query chunks against the cached state.
    """

    _BETA_MIN = 0.5
    _BETA_MAX = 32.0
    _MAX_SIM_ELEMS_EVAL = 1_048_576

    def __init__(self, channels: int, num_heads: int = 8, head_dim: int = 32) -> None:
        super().__init__()
        self.channels = channels
        self.num_heads = num_heads
        self.head_dim = head_dim
        proj_dim = num_heads * head_dim

        self.q_proj = nn.Linear(channels, proj_dim, bias=False)
        self.k_proj = nn.Linear(channels, proj_dim, bias=False)
        self.q_head_norm = _FusedRMSNorm(head_dim, eps=1e-6, elementwise_affine=False)
        self.k_head_norm = _FusedRMSNorm(head_dim, eps=1e-6, elementwise_affine=False)

        init_betas = torch.logspace(math.log10(1.5), math.log10(24.0), steps=num_heads)
        frac = ((init_betas - self._BETA_MIN) / (self._BETA_MAX - self._BETA_MIN)).clamp(1e-3, 1.0 - 1e-3)
        self.raw_beta = nn.Parameter(torch.log(frac / (1.0 - frac)))

        pair_dim = 3 * num_heads + 1
        self.query_gate = nn.Linear(channels, pair_dim, bias=True)
        nn.init.zeros_(self.query_gate.weight)
        nn.init.zeros_(self.query_gate.bias)

        s1 = nn.Linear(pair_dim, 48, bias=True)
        s2 = nn.Linear(48, 1, bias=True)
        nn.init.zeros_(s2.weight)
        nn.init.zeros_(s2.bias)
        self.pair_scorer = nn.Sequential(s1, nn.GELU(), s2)

        self.prior_a0 = nn.Parameter(torch.tensor([-0.37]))
        self.prior_a1 = nn.Parameter(torch.zeros(1))
        p1 = nn.Linear(3, 16, bias=True)
        p2 = nn.Linear(16, 1, bias=True)
        nn.init.zeros_(p2.weight)
        nn.init.constant_(p2.bias, -2.5)
        self.prior_mlp = nn.Sequential(p1, nn.GELU(), p2)

    def _betas(self) -> torch.Tensor:
        return self._BETA_MIN + (self._BETA_MAX - self._BETA_MIN) * torch.sigmoid(self.raw_beta.float())

    def build_state(
        self,
        h_ctx: torch.Tensor,
        y_ctx: torch.Tensor,
        num_slots: int,
    ) -> tuple[torch.Tensor, ...]:
        k_proj = self.k_proj(h_ctx).unflatten(-1, (self.num_heads, self.head_dim))
        k_normed = self.k_head_norm(k_proj)
        with _disable_autocast(h_ctx.device):
            k_unit = F.normalize(k_normed.float(), p=2.0, dim=-1, eps=1e-6)
            oh = F.one_hot(y_ctx.long().clamp(0, num_slots - 1), num_classes=num_slots).float()
            counts = oh.sum(dim=-2)
            present = counts > 0.5
            pres_f = present.float()
            log_n_c = counts.clamp_min(1.0).log()
            delta_prior, log_cnt = _compute_dirichlet_prior_delta(
                counts, pres_f, self.prior_a0, self.prior_a1, self.prior_mlp
            )
        return k_unit, oh, log_n_c, log_cnt, delta_prior, present

    def _score_chunk(
        self,
        h_qry: torch.Tensor,
        k_unit: torch.Tensor,
        oh: torch.Tensor,
        log_n_c: torch.Tensor,
        log_cnt: torch.Tensor,
        delta_prior: torch.Tensor,
        present: torch.Tensor,
    ) -> torch.Tensor:
        if k_unit.size(1) == 0:
            return h_qry.new_zeros((h_qry.size(0), h_qry.size(1), present.size(-1)))
        q_proj = self.q_proj(h_qry).unflatten(-1, (self.num_heads, self.head_dim))
        q_normed = self.q_head_norm(q_proj)
        gates_raw = self.query_gate(h_qry)
        with _disable_autocast(h_qry.device):
            q_unit = F.normalize(q_normed.float(), p=2.0, dim=-1, eps=1e-6)
            betas = self._betas()

            sim = torch.einsum("brhd,bmhd->bhrm", q_unit, k_unit)
            scaled = sim * betas[None, :, None, None]
            row_max = scaled.amax(dim=-1, keepdim=True)
            exp_w = torch.exp((scaled - row_max).clamp(min=-75.0, max=0.0))

            sum_exp = torch.einsum("bhrm,bmk->bhrk", exp_w, oh)
            sum_s_exp = torch.einsum("bhrm,bmk->bhrk", exp_w * sim, oh)

            pres_f = present[:, None, None, :].float()
            safe_sum = sum_exp.clamp_min(1e-35)

            log_dens = (row_max + torch.log(safe_sum) - log_n_c[:, None, None, :]) * pres_f
            tilde_l = (log_dens / betas[None, :, None, None]).clamp(-1.05, 1.05) * pres_f
            bar_s = (sum_s_exp / safe_sum).clamp(-1.05, 1.05) * pres_f
            k_act = pres_f.sum(dim=-1, keepdim=True).clamp_min(1.0)
            mean_ll = log_dens.sum(dim=-1, keepdim=True) / k_act
            centered_ll = ((log_dens - mean_ll) / 8.0).clamp(-4.0, 4.0) * pres_f

            tilde_l = tilde_l.permute(0, 2, 3, 1)
            bar_s = bar_s.permute(0, 2, 3, 1)
            centered_ll = centered_ll.permute(0, 2, 3, 1)
            l_cnt = log_cnt[:, None, :, None].expand(h_qry.size(0), h_qry.size(1), present.size(-1), 1)

            pair_feats = torch.cat((tilde_l, bar_s, centered_ll, l_cnt), dim=-1)
            gates = 1.0 + torch.tanh(gates_raw.float()).unsqueeze(-2)
            gated_feats = (pair_feats * gates).to(h_qry.dtype)
        delta_kde = self.pair_scorer(gated_feats).squeeze(-1)
        total_delta = delta_kde.float() + delta_prior.unsqueeze(-2)
        return total_delta.masked_fill(~present.unsqueeze(-2), 0.0).to(h_qry.dtype)

    def score_with_state(
        self,
        h_qry: torch.Tensor,
        state: tuple[torch.Tensor, ...],
    ) -> torch.Tensor:
        k_unit, oh, log_n_c, log_cnt, delta_prior, present = state
        r_q = h_qry.size(1)
        if r_q == 0:
            return h_qry.new_zeros((h_qry.size(0), 0, present.size(-1)))
        r_c = k_unit.size(1)
        if not torch.is_grad_enabled() and r_q * r_c > self._MAX_SIM_ELEMS_EVAL:
            q_step = max(1, self._MAX_SIM_ELEMS_EVAL // max(1, r_c))
            chunks = [
                self._score_chunk(
                    h_qry[:, s : min(r_q, s + q_step)],
                    k_unit,
                    oh,
                    log_n_c,
                    log_cnt,
                    delta_prior,
                    present,
                )
                for s in range(0, r_q, q_step)
            ]
            return torch.cat(chunks, dim=1)
        return self._score_chunk(h_qry, k_unit, oh, log_n_c, log_cnt, delta_prior, present)


def _build_knot_interp_matrix(knots: torch.Tensor, num_quantiles: int = 999) -> torch.Tensor:
    taus = torch.arange(1, num_quantiles + 1, dtype=torch.float32) / float(num_quantiles + 1)
    k = knots.numel()
    mat = torch.zeros((k, num_quantiles), dtype=torch.float32)
    idx_hi = torch.searchsorted(knots, taus, right=False).clamp(1, k - 1)
    idx_lo = idx_hi - 1
    k_lo = knots[idx_lo]
    k_hi = knots[idx_hi]
    frac = ((taus - k_lo) / (k_hi - k_lo).clamp_min(1e-8)).clamp(0.0, 1.0)
    cols = torch.arange(num_quantiles)
    mat[idx_lo, cols] = 1.0 - frac
    mat[idx_hi, cols] = frac
    return mat


class MultiScaleRegKrigingHead(nn.Module):
    """Strictly monotone multi-scale residual Kriging + empirical quantile prior head.

    Two-stage KV-cache module: ``build_state`` summarizes context rows once for caching,
    and ``apply_with_state`` refines query predictions against the cached state.
    """

    _BETA_MIN = 0.5
    _BETA_MAX = 32.0
    _MAX_SIM_ELEMS_EVAL = 1_048_576

    def __init__(
        self,
        channels: int,
        num_heads: int = 8,
        head_dim: int = 32,
        num_quantiles: int = 999,
    ) -> None:
        super().__init__()
        self.channels = channels
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.num_quantiles = num_quantiles
        # Quantile indices closest to standard-normal +/-1 sigma (Phi(+1)=0.8413, Phi(-1)=0.1587);
        # equals indices 840 and 158 for the default 999-quantile grid (tau=0.841 and tau=0.159).
        self._q_pos1s_idx = min(num_quantiles - 1, max(0, round(0.841344746 * (num_quantiles + 1)) - 1))
        self._q_neg1s_idx = min(num_quantiles - 1, max(0, round(0.158655254 * (num_quantiles + 1)) - 1))
        proj_dim = num_heads * head_dim

        self.q_proj = nn.Linear(channels, proj_dim, bias=False)
        self.k_proj = nn.Linear(channels, proj_dim, bias=False)
        self.q_head_norm = _FusedRMSNorm(head_dim, eps=1e-6, elementwise_affine=False)
        self.k_head_norm = _FusedRMSNorm(head_dim, eps=1e-6, elementwise_affine=False)

        init_betas = torch.logspace(math.log10(1.5), math.log10(24.0), steps=num_heads)
        frac = ((init_betas - self._BETA_MIN) / (self._BETA_MAX - self._BETA_MIN)).clamp(1e-3, 1.0 - 1e-3)
        self.raw_beta = nn.Parameter(torch.log(frac / (1.0 - frac)))

        knots = torch.tensor(
            [
                0.001, 0.005, 0.01, 0.02, 0.04, 0.06, 0.08, 0.10,
                0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50,
                0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90,
                0.92, 0.94, 0.96, 0.98, 0.99, 0.995, 0.999,
            ],
            dtype=torch.float32,
        )
        self.register_buffer("knot_taus", knots)
        self.register_buffer("interp_mat", _build_knot_interp_matrix(knots, num_quantiles))

        self.q_ctx_proj = nn.Linear(channels, 32, bias=True)
        gate_in = 32 + 3 * num_heads + 1
        g1 = nn.Linear(gate_in, 64, bias=True)
        g2 = nn.Linear(64, num_heads + 2, bias=True)
        nn.init.zeros_(g2.weight)
        nn.init.zeros_(g2.bias)
        self.gate_mlp = nn.Sequential(g1, nn.GELU(), g2)

    def _betas(self) -> torch.Tensor:
        return self._BETA_MIN + (self._BETA_MAX - self._BETA_MIN) * torch.sigmoid(self.raw_beta.float())

    def build_state(
        self,
        h_ctx: torch.Tensor,
        y_ctx: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        batch, r_c, _ = h_ctx.shape
        k_proj = self.k_proj(h_ctx).unflatten(-1, (self.num_heads, self.head_dim))
        k_normed = self.k_head_norm(k_proj)

        with _disable_autocast(h_ctx.device):
            k_unit = F.normalize(k_normed.float(), p=2.0, dim=-1, eps=1e-6)
            y_f = y_ctx.float().nan_to_num(0.0).clamp(-100.0, 100.0)
            log_n_ctx = torch.full(
                (batch,), math.log1p(max(1, r_c)) / 8.0, device=h_ctx.device, dtype=torch.float32
            )

            if r_c > 0:
                y_sorted, _ = y_f.sort(dim=-1)
                pos = self.knot_taus[None, :] * float(max(0, r_c - 1))
                lo = pos.floor().long().clamp(0, r_c - 1)
                hi = (lo + 1).clamp_max(r_c - 1)
                frac = pos - lo.float()
                q_prior_knots = (1.0 - frac) * y_sorted.gather(1, lo.expand(batch, -1)) + frac * y_sorted.gather(
                    1, hi.expand(batch, -1)
                )
                q_prior = torch.matmul(q_prior_knots, self.interp_mat)
            else:
                q_prior = y_f.new_zeros((batch, self.num_quantiles))

        return k_unit, y_f, q_prior, log_n_ctx

    def _score_chunk(
        self,
        h_qry: torch.Tensor,
        base_q: torch.Tensor,
        k_unit: torch.Tensor,
        y_ctx_f: torch.Tensor,
        q_prior: torch.Tensor,
        log_n_ctx: torch.Tensor,
    ) -> torch.Tensor:
        batch, r_q, _ = h_qry.shape
        r_c = k_unit.size(1)
        if r_c == 0:
            return base_q

        q_proj = self.q_proj(h_qry).unflatten(-1, (self.num_heads, self.head_dim))
        q_normed = self.q_head_norm(q_proj)
        q_ctx_feat = self.q_ctx_proj(h_qry)

        with _disable_autocast(h_qry.device):
            q_unit = F.normalize(q_normed.float(), p=2.0, dim=-1, eps=1e-6)
            betas = self._betas()

            sim = torch.einsum("brhd,bmhd->bhrm", q_unit, k_unit)
            w = torch.softmax(sim * betas[None, :, None, None], dim=-1)

            y_b = y_ctx_f[:, None, None, :]
            mu_h = (w * y_b).sum(dim=-1)
            var_h = (w * (y_b - mu_h.unsqueeze(-1)).square()).sum(dim=-1).clamp_min(0.0)
            sig_h = ((var_h + 1e-4).sqrt() - 1e-2).clamp(0.0, 20.0)
            ess_h = 1.0 / w.square().sum(dim=-1).clamp_min(1e-6)
            log_ess_h = (torch.log1p(ess_h) / 8.0).clamp(0.0, 2.0)

            bq = base_q.float()
            mu_base = bq.mean(dim=-1)
            r_base = bq - mu_base.unsqueeze(-1)
            sig_base = ((bq[..., self._q_pos1s_idx] - bq[..., self._q_neg1s_idx]) * 0.5).clamp(0.0, 20.0)

            mu_diff = (mu_h.transpose(1, 2) - mu_base.unsqueeze(-1)).clamp(-10.0, 10.0)
            log_sig_ratio = torch.log(
                (sig_h.transpose(1, 2) + 0.05) / (sig_base.unsqueeze(-1) + 0.05)
            ).clamp(-3.0, 3.0)
            ess_t = log_ess_h.transpose(1, 2)
            ln_t = log_n_ctx[:, None, None].expand(batch, r_q, 1)

            gate_in = torch.cat((q_ctx_feat.float(), mu_diff.abs(), log_sig_ratio, ess_t, ln_t), dim=-1)
            raw_out = self.gate_mlp(gate_in.to(self.gate_mlp[0].weight.dtype)).float()

            alpha_h = 0.5 * torch.tanh(raw_out[..., : self.num_heads])
            delta_s = 0.7 * torch.tanh(raw_out[..., self.num_heads : self.num_heads + 1])
            lam_prior = 0.35 * torch.sigmoid(raw_out[..., self.num_heads + 1 :] - 4.5)

            delta_mu = (alpha_h * mu_diff).sum(dim=-1, keepdim=True)
            scale_pos = torch.exp(delta_s)
            q_krig = mu_base.unsqueeze(-1) + delta_mu + scale_pos * r_base
            out_q = (1.0 - lam_prior) * q_krig + lam_prior * q_prior[:, None, :]
        return out_q.to(base_q.dtype)

    def apply_with_state(
        self,
        base_q: torch.Tensor,
        h_qry: torch.Tensor,
        state: tuple[torch.Tensor, ...],
    ) -> torch.Tensor:
        k_unit, y_ctx_f, q_prior, log_n_ctx = state
        r_q = h_qry.size(1)
        if r_q == 0:
            return base_q
        r_c = k_unit.size(1)
        if not torch.is_grad_enabled() and r_q * r_c > self._MAX_SIM_ELEMS_EVAL:
            q_step = max(1, self._MAX_SIM_ELEMS_EVAL // max(1, r_c))
            chunks = [
                self._score_chunk(
                    h_qry[:, s : min(r_q, s + q_step)],
                    base_q[:, s : min(r_q, s + q_step)],
                    k_unit,
                    y_ctx_f,
                    q_prior,
                    log_n_ctx,
                )
                for s in range(0, r_q, q_step)
            ]
            return torch.cat(chunks, dim=1)
        return self._score_chunk(h_qry, base_q, k_unit, y_ctx_f, q_prior, log_n_ctx)


# =============================================================================
# 4. ThinkcatModel Backbone & InferenceCache
# =============================================================================

_CELL_CHUNK_ELEMS = 2_000_000
_ROW_STEP_CAP = 16_384
_ROW_STEP_BUDGET = 1_048_576


def effective_gpu_vram_gb(device: torch.device) -> float:
    """Return effective CUDA VRAM in GiB, optionally capped by ``THINKCAT_GPU_VRAM_CAP_GB``."""
    tot_gb = torch.cuda.get_device_properties(device).total_memory / (1024**3)
    raw_cap = os.environ.get("THINKCAT_GPU_VRAM_CAP_GB", "").strip()
    if not raw_cap:
        return tot_gb
    try:
        cap_gb = float(raw_cap)
    except ValueError as exc:
        raise ValueError(
            f"THINKCAT_GPU_VRAM_CAP_GB must be a positive finite number, got {raw_cap!r}"
        ) from exc
    if not math.isfinite(cap_gb) or cap_gb <= 0.0:
        raise ValueError(f"THINKCAT_GPU_VRAM_CAP_GB must be a positive finite number, got {raw_cap!r}")
    return min(tot_gb, cap_gb)


class InferenceCache(dict):
    """Lightweight dictionary-backed KV cache supporting record, replay, and CPU offload."""

    def __init__(
        self,
        data: Any = (),
        *,
        recording: bool = False,
        replaying: bool = False,
    ) -> None:
        super().__init__(data)
        self.is_recording = recording
        self.is_replaying = replaying

    def to(self, device: torch.device | str) -> InferenceCache:
        moved = InferenceCache(
            {k: _move_tree(v, device) for k, v in self.items()},
            recording=self.is_recording,
            replaying=self.is_replaying,
        )
        return moved


class _BatchOffloadCache:
    """CPU-resident per-member cache container for ultra-wide batched inference."""

    __slots__ = ("entries",)

    def __init__(self, entries: list[dict[str, Any]]) -> None:
        self.entries = entries


def _move_tree(obj: Any, device: torch.device | str) -> Any:
    if isinstance(obj, InferenceCache):
        return obj.to(device)
    if torch.is_tensor(obj):
        return obj.to(device, non_blocking=False)
    if isinstance(obj, tuple):
        return tuple(_move_tree(x, device) for x in obj)
    if isinstance(obj, list):
        return [_move_tree(x, device) for x in obj]
    if isinstance(obj, dict):
        return {k: _move_tree(v, device) for k, v in obj.items()}
    return obj


class ThinkcatModel(nn.Module):
    """Thinkcat tabular foundation model for 10-slot classification or 999-quantile regression."""

    def __init__(self, config: ThinkcatConfig | None = None) -> None:
        super().__init__()
        self.config = config or ThinkcatConfig()
        cfg = self.config
        width = cfg.cell_channels
        out_dim = cfg.max_num_classes if cfg.task_type == "classification" else cfg.num_quantiles

        self.cell_embedding = CellEmbedding(cfg)
        self.cell_target = self._target_embedding(width)
        if cfg.use_cov2_gate and cfg.task_type == "classification":
            self.cov2_gate: nn.Module | None = ClassificationCov2Gate(width, num_slots=cfg.max_num_classes)
        elif cfg.use_cov2_gate and cfg.task_type == "regression":
            self.cov2_gate = RegressionCov2Gate(width)
        else:
            self.cov2_gate = None

        self.readout_token = nn.Parameter(torch.empty(cfg.num_readout_tokens, width))
        nn.init.trunc_normal_(self.readout_token, std=0.02)

        self.col_blocks = nn.ModuleList(ColumnBlock(cfg) for _ in range(cfg.num_embedding_layers))
        self.row_blocks = nn.ModuleList(
            TransformerBlock(width, cfg.num_embedding_heads, scaling="gated", rotary=True)
            for _ in range(cfg.num_embedding_layers)
        )
        self.row_norm = _FusedRMSNorm(width)
        readout_width = width * cfg.num_readout_tokens
        self.row_project: nn.Module = (
            nn.Identity()
            if readout_width == cfg.icl_channels
            else nn.Linear(readout_width, cfg.icl_channels)
        )
        self.icl_target = self._target_embedding(cfg.icl_channels)
        self.icl_blocks = nn.ModuleList(
            TransformerBlock(cfg.icl_channels, cfg.num_icl_heads, scaling="log")
            for _ in range(cfg.num_icl_layers)
        )
        self.norm = _FusedRMSNorm(cfg.icl_channels)
        self.head = nn.Sequential(
            nn.Linear(cfg.icl_channels, 2 * cfg.icl_channels),
            nn.GELU(),
            nn.Linear(2 * cfg.icl_channels, out_dim),
        )

        # Attribute name kept as ``column_metadata`` for safetensors checkpoint key compatibility;
        # takes pre-clip feature values (``x_preclip``) to compute context-fitted midrank ECDF features.
        self.column_metadata: ColumnECDFMetadata | None = (
            ColumnECDFMetadata(cfg) if cfg.use_column_ecdf else None
        )
        self.log_kde_head: MultiScaleLogKDEHead | None = (
            MultiScaleLogKDEHead(cfg.icl_channels)
            if (cfg.use_log_kde_head and cfg.task_type == "classification")
            else None
        )
        self.reg_kriging_head: MultiScaleRegKrigingHead | None = (
            MultiScaleRegKrigingHead(cfg.icl_channels, num_quantiles=cfg.num_quantiles)
            if (cfg.use_reg_kriging_head and cfg.task_type == "regression")
            else None
        )

    def _target_embedding(self, width: int) -> nn.Module:
        if self.config.task_type == "classification":
            return AffineLabelEmbedding(self.config.max_num_classes, width)
        return nn.Linear(1, width, bias=False)

    def _encode_target(self, layer: nn.Module, labels: torch.Tensor) -> torch.Tensor:
        if self.config.task_type == "classification":
            return layer(labels.long())
        return layer(labels.float()[..., None])

    def _apply_col_row_step(
        self,
        col_block: ColumnBlock,
        row_block: TransformerBlock,
        cells: torch.Tensor,
        readout: torch.Tensor,
        row_lengths: torch.Tensor,
        k_s: torch.Tensor,
        v_s: torch.Tensor,
        count: int,
        *,
        is_last: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run one column-attention replay + row-attention layer on a full or chunked tensor."""
        n_ind = col_block.inducing_points.shape[0]
        c_out = col_block.output.forward_cached_kv(
            cells.transpose(1, 2), k_s, v_s, n_ind
        ).transpose(1, 2)
        tokens = torch.cat((readout.to(c_out.dtype), c_out), dim=-2)
        q_tok = tokens[..., :count, :] if is_last else tokens
        tokens = row_block(q_tok, tokens, row_lengths)
        return tokens[..., :count, :], tokens[..., count:, :]

    def _icl_chunked(
        self,
        layer: TransformerBlock,
        q_rows: torch.Tensor,
        k_t: torch.Tensor,
        v_t: torch.Tensor,
        ctx_len: int,
        icl_step: int,
        *,
        query_kv_heads: int | None = None,
    ) -> torch.Tensor:
        """Apply one ICL transformer block with optional row-chunking under inference_mode."""
        if torch.is_grad_enabled() or q_rows.size(1) <= icl_step:
            return layer.forward_cached_kv(q_rows, k_t, v_t, ctx_len, query_kv_heads=query_kv_heads)
        return torch.cat(
            [
                layer.forward_cached_kv(
                    q_rows[:, s : min(q_rows.size(1), s + icl_step), :],
                    k_t,
                    v_t,
                    ctx_len,
                    query_kv_heads=query_kv_heads,
                )
                for s in range(0, q_rows.size(1), icl_step)
            ],
            dim=1,
        )

    def _encode_cells(
        self,
        x_b: torch.Tensor,
        cat_b: torch.Tensor,
        preclip_values: torch.Tensor | None,
        y_b: torch.Tensor,
        r_train: int,
        num_features: torch.Tensor,
        mean: torch.Tensor,
        row_step: int,
        *,
        recording: bool,
        cache: InferenceCache | None,
    ) -> torch.Tensor:
        """Embed cells and apply Cov2Gate + midrank ECDF features (chunked on very wide/tall tables)."""
        batch, rows, columns = x_b.shape
        use_chunked = (
            not torch.is_grad_enabled()
            and rows > row_step
            and (columns > 2048 or batch * rows * columns > _CELL_CHUNK_ELEMS)
        )
        if use_chunked:
            first_chunk = self.cell_embedding(x_b[:, :row_step], cat_b, mean)
            cells = torch.empty(
                (batch, rows, columns, first_chunk.shape[-1]),
                device=first_chunk.device,
                dtype=first_chunk.dtype,
            )
            cells[:, :row_step] = first_chunk
            del first_chunk
            for s in range(row_step, rows, row_step):
                e = min(rows, s + row_step)
                cells[:, s:e] = self.cell_embedding(x_b[:, s:e], cat_b, mean)
        else:
            cells = self.cell_embedding(x_b, cat_b, mean)

        if self.cov2_gate is not None:
            gate2 = self.cov2_gate.compute_gate(cells[:, :r_train], y_b)
            if recording and cache is not None:
                cache["thinkcat.cov2_gate"] = gate2
            if use_chunked:
                for s in range(0, rows, row_step):
                    e = min(rows, s + row_step)
                    cells[:, s:e] = self.cov2_gate.apply_gate(cells[:, s:e], gate2)
            else:
                cells = self.cov2_gate.apply_gate(cells, gate2)

        if self.column_metadata is not None:
            assert preclip_values is not None
            lengths = torch.full((batch,), r_train, device=x_b.device, dtype=torch.long)
            state = self.column_metadata.fit(preclip_values, lengths)
            if recording and cache is not None:
                cache["thinkcat.column_metadata"] = state
            if use_chunked:
                for s in range(0, rows, row_step):
                    e = min(rows, s + row_step)
                    cells[:, s:e] = self.column_metadata(
                        cells[:, s:e], preclip_values[:, s:e], num_features, state
                    )
            else:
                cells = self.column_metadata(cells, preclip_values, num_features, state)

        return cells

    def _forward_batch_offload(
        self,
        x: torch.Tensor,
        x_b: torch.Tensor,
        y: torch.Tensor,
        cat_b: torch.Tensor,
        preclip_values: torch.Tensor | None,
        lead_shape: torch.Size,
        rows: int,
        out_dim: int,
        cache: InferenceCache | None,
    ) -> torch.Tensor:
        """Sequential per-batch execution with CPU cache offload for very wide multi-task batches."""
        batch = x_b.size(0)
        if cache is not None and cache.is_replaying:
            if rows == 0:
                return x.new_empty((*lead_shape, 0, out_dim))
            offload: _BatchOffloadCache = cache["thinkcat.batch_offload"]
            y_empty = y.new_empty((1, 0))
            outs = []
            for b in range(batch):
                sub_cache = InferenceCache(_move_tree(offload.entries[b], x.device), replaying=True)
                px_b = None if preclip_values is None else preclip_values[b : b + 1]
                outs.append(
                    self.forward(
                        x_b[b : b + 1], y_empty, cat_b[b : b + 1], cache=sub_cache, x_preclip=px_b
                    )
                )
                del sub_cache
            return torch.cat(outs, dim=0).reshape(*lead_shape, rows, out_dim)

        recording_outer = cache is not None and cache.is_recording
        r_train_outer = y.size(-1)
        y_b_outer = y.expand(*lead_shape, r_train_outer).reshape(batch, r_train_outer)
        outs = []
        entries = []
        for b in range(batch):
            sub_cache = InferenceCache(recording=True) if recording_outer else None
            px_b = None if preclip_values is None else preclip_values[b : b + 1]
            outs.append(
                self.forward(
                    x_b[b : b + 1],
                    y_b_outer[b : b + 1],
                    cat_b[b : b + 1],
                    cache=sub_cache,
                    x_preclip=px_b,
                )
            )
            if recording_outer and sub_cache is not None:
                entries.append(_move_tree(dict(sub_cache), "cpu"))
                del sub_cache
        if recording_outer and cache is not None:
            cache["thinkcat.batch_offload"] = _BatchOffloadCache(entries)
        return torch.cat(outs, dim=0).reshape(*lead_shape, rows - r_train_outer, out_dim)

    def _forward_replay(
        self,
        x: torch.Tensor,
        x_b: torch.Tensor,
        y: torch.Tensor,
        categorical_mask: torch.Tensor,
        cat_b: torch.Tensor,
        x_preclip: torch.Tensor | None,
        preclip_values: torch.Tensor | None,
        lead_shape: torch.Size,
        num_features: torch.Tensor,
        row_lengths: torch.Tensor,
        row_step: int,
        icl_step: int,
        out_dim: int,
        cache: InferenceCache,
    ) -> torch.Tensor:
        """Query-only forward pass replaying a recorded :class:`InferenceCache`."""
        batch, rows, _ = x_b.shape
        if rows == 0:
            return x.new_empty((*lead_shape, 0, out_dim))
        if not torch.is_grad_enabled() and rows > row_step:
            return torch.cat(
                [
                    self.forward(
                        x[..., s : min(rows, s + row_step), :],
                        y,
                        categorical_mask,
                        cache=cache,
                        x_preclip=(
                            None
                            if x_preclip is None
                            else x_preclip[..., s : min(rows, s + row_step), :]
                        ),
                    )
                    for s in range(0, rows, row_step)
                ],
                dim=-2,
            )

        count = self.config.num_readout_tokens
        kv_heads = self.config.num_icl_key_value_heads_for_query
        mean = cache["thinkcat.cell_mean"]
        ctx_len = int(cache["thinkcat.ctx_len"].item())

        cells = self.cell_embedding(x_b, cat_b, mean)
        if self.cov2_gate is not None:
            cells = self.cov2_gate.apply_gate(cells, cache["thinkcat.cov2_gate"])
        if self.column_metadata is not None:
            assert preclip_values is not None
            cells = self.column_metadata(
                cells, preclip_values, num_features, cache["thinkcat.column_metadata"]
            )

        readout = self.readout_token[None, None].expand(batch, rows, -1, -1)
        last_idx = len(self.row_blocks) - 1
        for idx, (col_block, row_block) in enumerate(zip(self.col_blocks, self.row_blocks, strict=True)):
            k_s, v_s = cache[f"thinkcat.col_kv_{idx}"]
            readout, cells = self._apply_col_row_step(
                col_block, row_block, cells, readout, row_lengths, k_s, v_s, count, is_last=(idx == last_idx)
            )

        hidden = self.row_project(self.row_norm(readout).flatten(-2))
        for idx, layer in enumerate(self.icl_blocks):
            k_c, v_c = cache[f"thinkcat.icl_kv_{idx}"]
            hidden = self._icl_chunked(layer, hidden, k_c, v_c, ctx_len, icl_step, query_kv_heads=kv_heads)

        h_norm = self.norm(hidden)
        out = self.head(h_norm)
        if self.log_kde_head is not None:
            out = out + self.log_kde_head.score_with_state(h_norm, cache["thinkcat.log_kde_head"])
        if self.reg_kriging_head is not None:
            out = self.reg_kriging_head.apply_with_state(
                out, h_norm, cache["thinkcat.reg_kriging_head"]
            )
        return out.reshape(*lead_shape, rows, out_dim)

    def _run_col_row_blocks(
        self,
        cells: torch.Tensor,
        r_train: int,
        row_lengths: torch.Tensor,
        row_step: int,
        count: int,
        *,
        recording: bool,
        cache: InferenceCache | None,
    ) -> torch.Tensor:
        """Run alternating column/row transformer blocks on full or row-chunked cell tensors."""
        batch, rows, columns, _ = cells.shape
        ctx_lengths = torch.full((batch, 1), r_train, device=cells.device, dtype=torch.long)
        last_idx = len(self.row_blocks) - 1

        if torch.is_grad_enabled() or rows <= row_step:
            readout = self.readout_token[None, None].expand(batch, rows, -1, -1)
            for idx, (col_block, row_block) in enumerate(zip(self.col_blocks, self.row_blocks, strict=True)):
                summary = col_block.inducing(
                    col_block.inducing_points,
                    cells[:, :r_train, :].transpose(1, 2),
                    ctx_lengths,
                )
                k_s, v_s = col_block.output.project_kv(summary)
                if recording and cache is not None:
                    cache[f"thinkcat.col_kv_{idx}"] = (k_s, v_s)
                readout, cells = self._apply_col_row_step(
                    col_block, row_block, cells, readout, row_lengths, k_s, v_s, count, is_last=(idx == last_idx)
                )
            return readout

        readout = self.readout_token[None, None].expand(batch, rows, -1, -1).to(cells.dtype).clone()
        if cells.is_cuda:
            lim_gb = effective_gpu_vram_gb(cells.device)
            used_gb = torch.cuda.memory_allocated(cells.device) / (1024**3)
            headroom = max(4.0, lim_gb * 0.65 - used_gb) * (1024**3)
            bpc = max(1, batch * max(1, r_train) * cells.size(-1) * cells.element_size() * 6)
            int32_safe_cols = max(1, (1 << 30) // max(1, batch * max(1, r_train) * cells.size(-1)))
            col_step = max(1, min(columns, int(headroom // bpc), int32_safe_cols))
        else:
            col_step = max(1, min(columns, 4_000_000 // max(1, batch * max(1, r_train))))

        for idx, (col_block, row_block) in enumerate(zip(self.col_blocks, self.row_blocks, strict=True)):
            if columns <= col_step:
                summary = col_block.inducing(
                    col_block.inducing_points,
                    cells[:, :r_train, :].transpose(1, 2),
                    ctx_lengths,
                )
            else:
                summary = torch.cat(
                    [
                        col_block.inducing(
                            col_block.inducing_points,
                            cells[:, :r_train, c0 : min(columns, c0 + col_step)].transpose(1, 2),
                            ctx_lengths,
                        )
                        for c0 in range(0, columns, col_step)
                    ],
                    dim=1,
                )
            k_s, v_s = col_block.output.project_kv(summary)
            if recording and cache is not None:
                cache[f"thinkcat.col_kv_{idx}"] = (k_s, v_s)
            is_last = idx == last_idx
            for s in range(0, rows, row_step):
                e = min(rows, s + row_step)
                r_out, c_out = self._apply_col_row_step(
                    col_block, row_block, cells[:, s:e], readout[:, s:e], row_lengths, k_s, v_s, count, is_last=is_last
                )
                readout[:, s:e] = r_out
                if not is_last:
                    cells[:, s:e] = c_out
        return readout

    def _run_icl_blocks(
        self,
        hidden: torch.Tensor,
        r_train: int,
        icl_step: int,
        kv_heads: int | None,
        *,
        recording: bool,
        cache: InferenceCache | None,
    ) -> torch.Tensor:
        """Run in-context row transformer blocks and optionally record per-layer KV caches."""
        rows = hidden.size(1)
        for idx, layer in enumerate(self.icl_blocks):
            k_full, v_full = layer.project_kv(hidden[:, :r_train, :])
            k_cache = k_full[..., :kv_heads, :].contiguous() if kv_heads is not None else k_full
            v_cache = v_full[..., :kv_heads, :].contiguous() if kv_heads is not None else v_full
            if recording and cache is not None:
                cache[f"thinkcat.icl_kv_{idx}"] = (k_cache, v_cache)
            if kv_heads is None:
                hidden = self._icl_chunked(layer, hidden, k_full, v_full, r_train, icl_step)
            else:
                ctx_out = self._icl_chunked(layer, hidden[:, :r_train, :], k_full, v_full, r_train, icl_step)
                qry_out = (
                    self._icl_chunked(
                        layer, hidden[:, r_train:, :], k_cache, v_cache, r_train, icl_step, query_kv_heads=kv_heads
                    )
                    if rows > r_train
                    else ctx_out[:, :0, :]
                )
                hidden = torch.cat((ctx_out, qry_out), dim=1)
        return hidden

    def forward(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        categorical_mask: torch.Tensor,
        *,
        cache: InferenceCache | None = None,
        x_preclip: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Unpadded inference pass supporting one-shot, cache recording, and cache replay.

        Args:
            x: Feature tensor of shape ``[..., R, C]`` (context+query rows on one-shot/record,
                or query-only rows on cache replay).
            y: Context targets of shape ``[..., R_context]`` (empty on cache replay).
            categorical_mask: Boolean tensor of shape ``[..., C]``.
            cache: Optional :class:`InferenceCache` for KV-cache recording or replay.
            x_preclip: Pre-clip feature tensor of shape ``[..., R, C]`` for midrank ECDF features.

        Returns:
            Tensor of shape ``[..., R_query, 10]`` (classification) or ``[..., R_query, 999]``
            (regression).
        """
        lead_shape = x.shape[:-2]
        rows, columns = x.shape[-2], x.shape[-1]
        batch = math.prod(lead_shape) or 1
        out_dim = (
            self.config.max_num_classes
            if self.config.task_type == "classification"
            else self.config.num_quantiles
        )

        x_b = x.expand(*lead_shape, rows, columns).reshape(batch, rows, columns)
        cat_b = (
            categorical_mask.expand(*lead_shape, columns)
            .reshape(batch, columns)
            .to(device=x.device, dtype=torch.bool)
        )
        preclip_values = None
        if self.column_metadata is not None:
            src_preclip = x if x_preclip is None else x_preclip
            if src_preclip.shape[-2:] != x.shape[-2:]:
                raise ValueError("x_preclip must match the last two dimensions of x")
            preclip_values = src_preclip.expand(*lead_shape, rows, columns).reshape(batch, rows, columns)

        num_features = torch.full((batch,), columns, device=x.device, dtype=torch.long)
        count = self.config.num_readout_tokens
        row_lengths = torch.full((batch, 1), count + columns, device=x.device, dtype=torch.long)
        kv_heads = self.config.num_icl_key_value_heads_for_query

        row_scale = 1.0
        if not torch.is_grad_enabled() and x.is_cuda:
            lim_gb = effective_gpu_vram_gb(x.device)
            row_scale = max(1.0, min(4.0, lim_gb / 24.0))
        row_step = max(
            32,
            min(
                int(_ROW_STEP_CAP * row_scale),
                int(_ROW_STEP_BUDGET * row_scale) // max(1, batch * max(1, columns + count)),
            ),
        )
        icl_step = max(1024, 32_768 // max(1, batch))

        # Path 1: Batch-offload sequential fallback when batch * columns is very wide
        if (
            not torch.is_grad_enabled()
            and batch > 1
            and (
                (cache is not None and cache.is_replaying and "thinkcat.batch_offload" in cache)
                or batch * columns > 8192
                or batch * rows * columns > 4_000_000
            )
        ):
            return self._forward_batch_offload(
                x, x_b, y, cat_b, preclip_values, lead_shape, rows, out_dim, cache
            )

        # Path 2: Cache replay (query-only forward)
        if cache is not None and cache.is_replaying:
            return self._forward_replay(
                x,
                x_b,
                y,
                categorical_mask,
                cat_b,
                x_preclip,
                preclip_values,
                lead_shape,
                num_features,
                row_lengths,
                row_step,
                icl_step,
                out_dim,
                cache,
            )

        # Path 3: Context encoding + optional query pass (and optional cache recording)
        recording = cache is not None and cache.is_recording
        r_train = y.size(-1)
        y_b = y.expand(*lead_shape, r_train).reshape(batch, r_train)
        mean = x_b[:, :r_train, :].nanmean(dim=1, keepdim=True).nan_to_num(nan=0.0)
        if recording and cache is not None:
            cache["thinkcat.cell_mean"] = mean
            cache["thinkcat.ctx_len"] = torch.tensor(r_train, dtype=torch.int64)

        cells = self._encode_cells(
            x_b,
            cat_b,
            preclip_values,
            y_b,
            r_train,
            num_features,
            mean,
            row_step,
            recording=recording,
            cache=cache,
        )
        if r_train > 0:
            cell_labels = self._encode_target(self.cell_target, y_b).to(cells.dtype)
            if not torch.is_grad_enabled():
                cells[:, :r_train].add_(cell_labels[:, :, None])
            elif r_train == rows:
                cells = cells + cell_labels[:, :, None]
            else:
                cells[:, :r_train] = cells[:, :r_train] + cell_labels[:, :, None]

        readout = self._run_col_row_blocks(
            cells, r_train, row_lengths, row_step, count, recording=recording, cache=cache
        )
        del cells

        hidden = self.row_project(self.row_norm(readout).flatten(-2))
        del readout
        if r_train > 0:
            row_labels = self._encode_target(self.icl_target, y_b).to(hidden.dtype)
            if r_train == rows:
                hidden = hidden + row_labels
            else:
                hidden[:, :r_train] = hidden[:, :r_train] + row_labels

        hidden = self._run_icl_blocks(hidden, r_train, icl_step, kv_heads, recording=recording, cache=cache)

        h_norm = self.norm(hidden)
        h_qry = h_norm[:, r_train:, :]
        out_qry = self.head(h_qry)
        if self.log_kde_head is not None:
            state = self.log_kde_head.build_state(h_norm[:, :r_train], y_b, self.config.max_num_classes)
            if recording and cache is not None:
                cache["thinkcat.log_kde_head"] = state
            if h_qry.size(1) > 0:
                out_qry = out_qry + self.log_kde_head.score_with_state(h_qry, state)
        if self.reg_kriging_head is not None:
            state = self.reg_kriging_head.build_state(h_norm[:, :r_train], y_b)
            if recording and cache is not None:
                cache["thinkcat.reg_kriging_head"] = state
            if h_qry.size(1) > 0:
                out_qry = self.reg_kriging_head.apply_with_state(out_qry, h_qry, state)
        return out_qry.reshape(*lead_shape, rows - r_train, out_dim)
