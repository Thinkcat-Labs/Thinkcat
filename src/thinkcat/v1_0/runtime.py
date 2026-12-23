"""Inference runtime: AMP fallback ladder, KV-cache management, query chunking, and OOM guards."""

from __future__ import annotations

import gc
import math
import threading
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch

from .model import InferenceCache, ThinkcatModel, effective_gpu_vram_gb
from .processing import ECOC, FittedMemberTransform

PrecisionMode = Literal["auto", "fp16", "bf16", "fp32"]

CONTEXT_FALLBACK_LADDER: tuple[int, ...] = (200_000, 100_000, 50_000, 20_000, 10_000, 4_096)
MIN_QUERY_CHUNK = 512

_CUDA_BACKEND_LOCK = threading.Lock()
_CUDA_BACKENDS_READY = False
_CUDA_CACHE_LOCK = threading.Lock()


def _autocast_ctx(device: torch.device, dtype: torch.dtype | None):
    """Enter CUDA AMP autocast when requested; no-op on non-CUDA backends (PyTorch 2.4 MPS safe)."""
    if device.type == "cuda" and dtype is not None:
        return torch.amp.autocast(device_type="cuda", dtype=dtype, enabled=True)
    return nullcontext()


def _safe_empty_cache(device: torch.device | None = None) -> None:
    """Thread-safe accelerator cache release (CUDA expandable_segments + multi-GPU, or MPS)."""
    if device is not None and device.type == "mps":
        if hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
            torch.mps.empty_cache()
        return
    if not torch.cuda.is_available():
        return
    with _CUDA_CACHE_LOCK:
        if device is not None and device.type == "cuda":
            with torch.cuda.device(device):
                torch.cuda.synchronize(device)
                torch.cuda.empty_cache()
        else:
            torch.cuda.empty_cache()


def is_cuda_oom(exc: BaseException) -> bool:
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    msg = str(exc).lower()
    return "out of memory" in msg or "cudaerrormemoryallocation" in msg


def configure_cuda_backends() -> None:
    """Configure CUDA SDPA and matmul precision once per process (thread-safe for multi-GPU)."""
    global _CUDA_BACKENDS_READY
    if _CUDA_BACKENDS_READY:
        return
    with _CUDA_BACKEND_LOCK:
        if _CUDA_BACKENDS_READY:
            return
        if torch.cuda.is_available():
            torch.set_float32_matmul_precision("high")
            if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
                torch.backends.cuda.enable_cudnn_sdp(False)
        _CUDA_BACKENDS_READY = True


def amp_ladder(device: torch.device, precision: PrecisionMode) -> tuple[torch.dtype | None, ...]:
    """Return ordered autocast dtype fallback ladder (None means FP32)."""
    if device.type != "cuda":
        return (None,)
    if precision == "fp32":
        return (None,)
    if precision == "bf16":
        return (torch.bfloat16, None)
    if precision == "fp16":
        return (torch.float16, torch.bfloat16, None)
    # "auto": FP16-first with automatic BF16 -> FP32 overflow fallback
    return (torch.float16, torch.bfloat16, None)


def context_cap_schedule(n_train: int) -> list[int | None]:
    """Return ordered OOM fallback context-row caps (starting with uncapped ``None``)."""
    caps: list[int | None] = [None]
    caps.extend(c for c in CONTEXT_FALLBACK_LADDER if c < n_train)
    return caps


def default_query_chunk(device: torch.device) -> int:
    if device.type != "cuda":
        return 2048
    tot_gb = effective_gpu_vram_gb(device)
    return 32_768 if tot_gb >= 90.0 else 8_192


def default_kv_replay_chunk(device: torch.device) -> int:
    """Query chunk size during KV-cache replay (no context re-encoding -> low VRAM)."""
    if device.type != "cuda":
        return 2048
    tot_gb = effective_gpu_vram_gb(device)
    if tot_gb >= 70.0:
        return 32_768
    if tot_gb >= 40.0:
        return 16_384
    return 8_192


def estimate_member_kv_bytes(
    model: ThinkcatModel,
    n_rows: int,
    n_cols: int,
    *,
    num_classes: int | None = None,
    max_classes: int | None = None,
) -> int:
    """Estimate bytes required to store one ensemble member's KV-cache (FP16/BF16 K+V)."""
    cfg = model.config
    eff_max_classes = cfg.max_num_classes if max_classes is None else max_classes
    num_codes = 1
    if num_classes is not None and num_classes > eff_max_classes:
        rest_idx = eff_max_classes - 1
        num_codes = max(
            math.ceil(num_classes / rest_idx),
            4 * math.ceil(math.log(num_classes, eff_max_classes)),
        )
    kv_ratio = (
        float(cfg.num_icl_key_value_heads_for_query) / float(cfg.num_icl_heads)
        if cfg.num_icl_key_value_heads_for_query
        else 1.0
    )
    icl_bytes = int(cfg.num_icl_layers * 2 * num_codes * n_rows * cfg.icl_channels * kv_ratio * 2)
    col_bytes = int(
        cfg.num_embedding_layers * 2 * num_codes * max(1, n_cols) * cfg.num_inducing_points * cfg.cell_channels * 2
    )
    return icl_bytes + col_bytes


def _can_fit_ephemeral_kv(
    model: ThinkcatModel,
    n_ctx: int,
    n_cols: int,
    device: torch.device,
    *,
    num_classes: int | None,
) -> bool:
    """Return True when a single member's ephemeral KV-cache fits safely in free GPU VRAM."""
    if device.type != "cuda" or not torch.cuda.is_available():
        return False
    cap_b = int(effective_gpu_vram_gb(device) * (1024**3))
    try:
        free_b, _ = torch.cuda.mem_get_info(device)
    except Exception:
        return False
    eff_free_b = min(int(free_b), cap_b)
    kv_bytes = estimate_member_kv_bytes(model, n_ctx, n_cols, num_classes=num_classes)
    # Require >= 45% VRAM headroom for context encoding + query replay activations
    return kv_bytes <= int(eff_free_b * 0.55)


@dataclass
class PreparedMember:
    """Context tensors and optional KV-cache state for a single fitted ensemble member."""

    transform: FittedMemberTransform
    x_ctx: np.ndarray  # [R_c, C] float32
    x_preclip_ctx: np.ndarray  # [R_c, C] float32 (pre-clip values for midrank ECDF)
    cat_mask: np.ndarray  # [C] bool
    y_ctx: np.ndarray  # [R_c] int64 or float32
    class_shift: int = 0
    flip_target: bool = False
    kv_cache: InferenceCache | None = None
    kv_amp_dtype: torch.dtype | None = None
    kv_offloaded: bool = False


def _run_member_forward(
    model: ThinkcatModel,
    ecoc: ECOC | None,
    x_t: torch.Tensor,
    y_t: torch.Tensor,
    x_preclip_t: torch.Tensor,
    cat_t: torch.Tensor,
    *,
    num_classes: int | None,
    cache: InferenceCache | None,
    generator: torch.Generator | None,
) -> torch.Tensor:
    if ecoc is not None and num_classes is not None and num_classes > ecoc.max_classes:
        return ecoc.forward(
            model.forward,
            x_t,
            y_t,
            num_classes=num_classes,
            cache=cache,
            generator=generator,
            categorical_mask=cat_t,
            x_preclip=x_preclip_t,
        )
    out = model(x_t, y_t, cat_t, cache=cache, x_preclip=x_preclip_t)
    if num_classes is not None:
        out = out[..., :num_classes]
    return out


def record_member_kv_cache(
    model: ThinkcatModel,
    member: PreparedMember,
    *,
    device: torch.device,
    precision: PrecisionMode,
    num_classes: int | None,
    seed: int,
    ecoc: ECOC | None = None,
    offload_to_cpu: bool = False,
) -> bool:
    """Populate ``member.kv_cache`` using context rows only; returns False if CUDA OOM occurred."""
    configure_cuda_backends()
    x_c = torch.from_numpy(member.x_ctx).to(device=device, dtype=torch.float32).unsqueeze(0)
    preclip_c = torch.from_numpy(member.x_preclip_ctx).to(device=device, dtype=torch.float32).unsqueeze(0)
    cat_t = torch.from_numpy(member.cat_mask).to(device=device, dtype=torch.bool).unsqueeze(0)
    y_dtype = torch.long if num_classes is not None else torch.float32
    y_c = torch.from_numpy(member.y_ctx).to(device=device, dtype=y_dtype).unsqueeze(0)

    for amp_dtype in amp_ladder(device, precision):
        cache = InferenceCache(recording=True)
        gen = torch.Generator(device=device).manual_seed(int(seed))
        try:
            with torch.inference_mode(), _autocast_ctx(device, amp_dtype):
                _run_member_forward(
                    model,
                    ecoc,
                    x_c,
                    y_c,
                    preclip_c,
                    cat_t,
                    num_classes=num_classes,
                    cache=cache,
                    generator=gen,
                )
            cache.is_recording = False
            cache.is_replaying = True
            if "ecoc.model_cache" in cache and cache["ecoc.model_cache"] is not None:
                cache["ecoc.model_cache"].is_recording = False
                cache["ecoc.model_cache"].is_replaying = True
            if offload_to_cpu and device.type == "cuda":
                member.kv_cache = cache.to("cpu")
                member.kv_offloaded = True
                del cache
                _safe_empty_cache(device)
            else:
                member.kv_cache = cache
                member.kv_offloaded = False
            member.kv_amp_dtype = amp_dtype
            return True
        except Exception as exc:
            del cache
            if is_cuda_oom(exc):
                _safe_empty_cache(device)
                member.kv_cache = None
                member.kv_amp_dtype = None
                member.kv_offloaded = False
                return False
            raise
    return False


def _cache_needs_transfer(kv_cache: InferenceCache, device: torch.device) -> bool:
    """Return True if any tensor stored in ``kv_cache`` (including nested ECOC caches) is not on ``device``."""
    for v in kv_cache.values():
        if isinstance(v, InferenceCache):
            if _cache_needs_transfer(v, device):
                return True
        elif isinstance(v, torch.Tensor):
            if v.device != device:
                return True
        elif isinstance(v, tuple | list):
            for item in v:
                if isinstance(item, InferenceCache) and _cache_needs_transfer(item, device):
                    return True
                if isinstance(item, torch.Tensor) and item.device != device:
                    return True
    return False


def _replay_member_kv(
    model: ThinkcatModel,
    kv_cache: InferenceCache,
    kv_amp_dtype: torch.dtype | None,
    kv_offloaded: bool,
    cat_t: torch.Tensor,
    x_qry: np.ndarray,
    x_preclip_qry: np.ndarray,
    *,
    device: torch.device,
    num_classes: int | None,
    ecoc: ECOC | None,
    q_chunk: int,
) -> np.ndarray | None:
    """Replay a recorded KV-cache across query chunks; return None on OOM or non-finite outputs."""
    n_te = x_qry.shape[0]
    y_empty = torch.empty((1, 0), device=device, dtype=torch.long if num_classes is not None else torch.float32)
    chunks: list[np.ndarray] = []
    pos = 0
    cur_chunk = q_chunk
    nonfinite = False
    need_transfer = kv_offloaded or _cache_needs_transfer(kv_cache, device)
    active_cache: InferenceCache | None = None
    try:
        active_cache = kv_cache.to(device) if need_transfer else kv_cache
        while pos < n_te:
            end = min(n_te, pos + cur_chunk)
            xq = torch.from_numpy(x_qry[pos:end]).to(device=device, dtype=torch.float32).unsqueeze(0)
            pxq = torch.from_numpy(x_preclip_qry[pos:end]).to(device=device, dtype=torch.float32).unsqueeze(0)
            try:
                with torch.inference_mode(), _autocast_ctx(device, kv_amp_dtype):
                    out = _run_member_forward(
                        model,
                        ecoc,
                        xq,
                        y_empty,
                        pxq,
                        cat_t,
                        num_classes=num_classes,
                        cache=active_cache,
                        generator=None,
                    )
                arr = out.squeeze(0).float().cpu().numpy()
                if not np.isfinite(arr).all():
                    nonfinite = True
                    break
                chunks.append(arr)
                pos = end
            except Exception as exc:
                if not is_cuda_oom(exc):
                    raise
                del xq, pxq
                _safe_empty_cache(device)
                if cur_chunk <= MIN_QUERY_CHUNK:
                    nonfinite = True  # Trigger uncached fallback with smaller chunks / cap
                    break
                cur_chunk = max(MIN_QUERY_CHUNK, cur_chunk // 2)
    except Exception as exc:
        if not is_cuda_oom(exc):
            raise
        nonfinite = True
    finally:
        if need_transfer and active_cache is not None:
            del active_cache
    if nonfinite:
        return None
    return np.concatenate(chunks, axis=0)


def _predict_member_oneshot(
    model: ThinkcatModel,
    member: PreparedMember,
    cat_t: torch.Tensor,
    x_qry: np.ndarray,
    x_preclip_qry: np.ndarray,
    *,
    device: torch.device,
    precision: PrecisionMode,
    num_classes: int | None,
    seed: int,
    ecoc: ECOC | None,
    q_chunk: int,
) -> np.ndarray:
    """Uncached one-shot fallback with context-cap ladder, AMP overflow fallback, and OOM chunk halving."""
    n_te = x_qry.shape[0]
    y_dtype = torch.long if num_classes is not None else torch.float32
    n_ctx_total = member.x_ctx.shape[0]
    cap_schedule = context_cap_schedule(n_ctx_total)
    ladder = amp_ladder(device, precision)

    for cap_idx, ctx_cap in enumerate(cap_schedule):
        if ctx_cap is None or ctx_cap >= n_ctx_total:
            x_ctx_use, preclip_ctx_use, y_ctx_use = member.x_ctx, member.x_preclip_ctx, member.y_ctx
        else:
            rng_cap = np.random.default_rng(int(seed) + 7919)
            if num_classes is not None:
                uniq_c = np.unique(member.y_ctx)
                must = [int(rng_cap.choice(np.where(member.y_ctx == c)[0])) for c in uniq_c]
                keep_set = set(must)
                rem = np.array([i for i in range(n_ctx_total) if i not in keep_set], dtype=np.int64)
                extra = rng_cap.choice(rem, size=max(0, ctx_cap - len(must)), replace=False)
                sel = np.sort(np.concatenate([np.array(must, dtype=np.int64), extra]))
            else:
                sel = np.sort(rng_cap.choice(n_ctx_total, size=ctx_cap, replace=False))
            x_ctx_use = member.x_ctx[sel]
            preclip_ctx_use = member.x_preclip_ctx[sel]
            y_ctx_use = member.y_ctx[sel]

        x_c_t = preclip_c_t = y_c_t = None
        try:
            x_c_t = torch.from_numpy(x_ctx_use).to(device=device, dtype=torch.float32).unsqueeze(0)
            preclip_c_t = torch.from_numpy(preclip_ctx_use).to(device=device, dtype=torch.float32).unsqueeze(0)
            y_c_t = torch.from_numpy(y_ctx_use).to(device=device, dtype=y_dtype).unsqueeze(0)

            for amp_dtype in ladder:
                chunks = []
                pos = 0
                cur_chunk = q_chunk
                nonfinite = False
                while pos < n_te:
                    end = min(n_te, pos + cur_chunk)
                    xq = torch.from_numpy(x_qry[pos:end]).to(device=device, dtype=torch.float32).unsqueeze(0)
                    pxq = torch.from_numpy(x_preclip_qry[pos:end]).to(device=device, dtype=torch.float32).unsqueeze(0)
                    x_full = torch.cat((x_c_t, xq), dim=1)
                    preclip_full = torch.cat((preclip_c_t, pxq), dim=1)
                    gen = torch.Generator(device=device).manual_seed(int(seed))
                    try:
                        with torch.inference_mode(), _autocast_ctx(device, amp_dtype):
                            out = _run_member_forward(
                                model,
                                ecoc,
                                x_full,
                                y_c_t,
                                preclip_full,
                                cat_t,
                                num_classes=num_classes,
                                cache=None,
                                generator=gen,
                            )
                        arr = out.squeeze(0).float().cpu().numpy()
                        if not np.isfinite(arr).all():
                            nonfinite = True
                            break
                        chunks.append(arr)
                        pos = end
                    except Exception as exc:
                        if not is_cuda_oom(exc):
                            raise
                        del xq, pxq, x_full, preclip_full
                        _safe_empty_cache(device)
                        gc.collect()
                        if cur_chunk <= MIN_QUERY_CHUNK:
                            raise
                        cur_chunk = max(MIN_QUERY_CHUNK, cur_chunk // 2)
                if not nonfinite:
                    return np.concatenate(chunks, axis=0)
                if amp_dtype is None:
                    raise FloatingPointError("Thinkcat inference produced non-finite values even in float32")
        except Exception as exc:
            if not is_cuda_oom(exc) or cap_idx == len(cap_schedule) - 1:
                raise
            del x_c_t, preclip_c_t, y_c_t
            _safe_empty_cache(device)
            gc.collect()
    raise RuntimeError("Unreachable")


def predict_member(
    model: ThinkcatModel,
    member: PreparedMember,
    x_qry: np.ndarray,
    x_preclip_qry: np.ndarray,
    *,
    device: torch.device,
    precision: PrecisionMode,
    num_classes: int | None,
    seed: int,
    ecoc: ECOC | None = None,
    query_chunk_size: int | None = None,
    streaming_kv_cache: bool = True,
) -> np.ndarray:
    """Predict query rows for one member using persistent KV-cache, ephemeral streaming KV-cache, or one-shot."""
    configure_cuda_backends()
    n_te = x_qry.shape[0]
    if n_te == 0:
        out_dim = int(num_classes) if num_classes is not None else model.config.num_quantiles
        return np.empty((0, out_dim), dtype=np.float32)

    q_chunk = int(query_chunk_size or default_query_chunk(device))
    replay_chunk = int(query_chunk_size or default_kv_replay_chunk(device))
    cat_t = torch.from_numpy(member.cat_mask).to(device=device, dtype=torch.bool).unsqueeze(0)

    # Path 1: Replay persistent KV-cache (recorded during fit())
    if member.kv_cache is not None and member.kv_cache.is_replaying:
        replayed = _replay_member_kv(
            model,
            member.kv_cache,
            member.kv_amp_dtype,
            member.kv_offloaded,
            cat_t,
            x_qry,
            x_preclip_qry,
            device=device,
            num_classes=num_classes,
            ecoc=ecoc,
            q_chunk=replay_chunk,
        )
        if replayed is not None:
            return replayed

    # Path 2: Ephemeral single-member streaming KV-cache when query spans multiple chunks.
    # Encodes the context ONCE on GPU, replays all query chunks, and immediately frees VRAM.
    # Avoids 10-30x redundant context re-encoding on 100k-200k row tables with zero persistent RAM.
    if (
        streaming_kv_cache
        and member.kv_cache is None
        and n_te > q_chunk
        and device.type == "cuda"
        and _can_fit_ephemeral_kv(
            model, member.x_ctx.shape[0], member.x_ctx.shape[1], device, num_classes=num_classes
        )
    ):
        ephem = PreparedMember(
            transform=member.transform,
            x_ctx=member.x_ctx,
            x_preclip_ctx=member.x_preclip_ctx,
            cat_mask=member.cat_mask,
            y_ctx=member.y_ctx,
            class_shift=member.class_shift,
            flip_target=member.flip_target,
        )
        try:
            ok = record_member_kv_cache(
                model,
                ephem,
                device=device,
                precision=precision,
                num_classes=num_classes,
                seed=seed,
                ecoc=ecoc,
                offload_to_cpu=False,
            )
            if ok and ephem.kv_cache is not None and ephem.kv_cache.is_replaying:
                replayed = _replay_member_kv(
                    model,
                    ephem.kv_cache,
                    ephem.kv_amp_dtype,
                    False,
                    cat_t,
                    x_qry,
                    x_preclip_qry,
                    device=device,
                    num_classes=num_classes,
                    ecoc=ecoc,
                    q_chunk=replay_chunk,
                )
                if replayed is not None:
                    return replayed
        finally:
            ephem.kv_cache = None
            ephem.kv_amp_dtype = None
            del ephem
            # Do NOT call torch.cuda.empty_cache() here: freeing references returns VRAM to this
            # GPU's caching allocator immediately without triggering cross-GPU expandable_segments
            # unmap races in multi-GPU ThreadPoolExecutor.

    # Path 3: One-shot fallback with context-cap ladder, AMP overflow fallback & OOM query-chunk halving
    return _predict_member_oneshot(
        model,
        member,
        cat_t,
        x_qry,
        x_preclip_qry,
        device=device,
        precision=precision,
        num_classes=num_classes,
        seed=seed,
        ecoc=ecoc,
        q_chunk=q_chunk,
    )
