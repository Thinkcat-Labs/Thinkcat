"""Scikit-learn compatible estimators for Thinkcat classification and regression."""

from __future__ import annotations

import copy
import ctypes
import math
import os
import queue
import sys
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import torch
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.utils.validation import check_is_fitted

from .checkpoints import (
    DEFAULT_HF_REPO,
    DEFAULT_HF_REVISION,
    load_pretrained_model,
    resolve_devices,
)
from .config import ModelSize
from .model import ThinkcatModel, effective_gpu_vram_gb
from .processing import (
    ECOC,
    aggregate_classification,
    aggregate_regression_point,
    aggregate_regression_quantiles,
    as_dataframe,
    build_classification_plan,
    build_regression_plan,
    clean_table,
    fit_group_transforms,
    fit_svd_state,
    fit_table_preprocessor,
    interpolate_quantiles,
)
from .runtime import (
    PrecisionMode,
    PreparedMember,
    estimate_member_kv_bytes,
    predict_member,
    record_member_kv_cache,
)

RegressionOutputType = Literal["mean", "median", "quantiles", "raw"]
InferenceMode = Literal["default", "fast"]
MaxFeaturesMode = int | Literal["auto"] | None
MODE_N_ESTIMATORS: dict[str, int] = {
    "default": 16,
    "fast": 8,
}

_AUTO_MEM_BUDGET_HIGH = 36_000_000
_AUTO_FLOPS_BUDGET_HIGH = 40_000_000_000
_AUTO_MEM_BUDGET_LOW = 18_000_000
_AUTO_FLOPS_BUDGET_LOW = 20_000_000_000
_AUTO_LOW_VRAM_THRESHOLD_GB = 36.0
_AUTO_BASE_FEATURES = 500
_AUTO_MAX_FEATURES = 10_000
_AUTO_TARGET_COVERAGE = 4


def resolve_max_features(
    max_features: MaxFeaturesMode,
    *,
    n_rows: int,
    n_cols: int,
    n_estimators: int,
    device: torch.device | None = None,
) -> int | None:
    """Resolve ``max_features`` (``'auto'``, positive int, or ``None``) into an integer column cap.

    Under ``'auto'``:
      - Tables with ``n_cols <= 500`` keep all columns unchanged.
      - Wide tables (``n_cols > 500``) scale up deterministically while maintaining at least
        ``4x`` Latin-square ensemble feature coverage (``floor(4 * n_cols / n_estimators)``:
        widens above 2,000 cols at ``E=16`` and above 1,000 cols at ``E=8`` to preserve
        random-subspace bagging diversity on medium-wide tables) and staying within ``O(N*C)``
        memory and ``O(N*C^2)`` row-attention compute budgets (uniform across all >= 36 GiB
        GPUs, with an automatic safe downshift on < 36 GiB GPUs).
    """
    if max_features is None:
        return None
    if isinstance(max_features, bool):
        raise ValueError(f"max_features must be 'auto', a positive int, or None; got {max_features!r}")
    if isinstance(max_features, str):
        if max_features != "auto":
            raise ValueError(
                f"Unsupported max_features={max_features!r}; expected 'auto', a positive int, or None"
            )
    else:
        val = int(max_features)
        if val < 1:
            raise ValueError(f"max_features must be >= 1, got {max_features!r}")
        return val

    p = int(n_cols)
    if p <= _AUTO_BASE_FEATURES:
        return _AUTO_BASE_FEATURES

    low_vram = False
    if device is not None and device.type == "cuda" and torch.cuda.is_available():
        low_vram = effective_gpu_vram_gb(device) < _AUTO_LOW_VRAM_THRESHOLD_GB

    mem_budget = _AUTO_MEM_BUDGET_LOW if low_vram else _AUTO_MEM_BUDGET_HIGH
    flops_budget = _AUTO_FLOPS_BUDGET_LOW if low_vram else _AUTO_FLOPS_BUDGET_HIGH
    n = max(1, int(n_rows))
    hw_cap = max(
        _AUTO_BASE_FEATURES,
        min(_AUTO_MAX_FEATURES, min(mem_budget // n, math.isqrt(flops_budget // n))),
    )
    e = max(1, int(n_estimators))
    bag_cap = p if e <= _AUTO_TARGET_COVERAGE else max(_AUTO_BASE_FEATURES, (_AUTO_TARGET_COVERAGE * p) // e)
    return max(_AUTO_BASE_FEATURES, min(p, hw_cap, bag_cap))


def _available_host_ram_bytes() -> int:
    """Return available host/container RAM in bytes across Linux (cgroup-aware), Windows, and macOS."""
    avail: int | None = None
    if sys.platform == "win32":
        try:
            class _MemoryStatusEx(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MemoryStatusEx()
            stat.dwLength = ctypes.sizeof(_MemoryStatusEx)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):  # type: ignore[attr-defined]
                avail = int(stat.ullAvailPhys)
        except Exception:
            pass
    elif sys.platform == "darwin":
        try:
            total = int(os.sysconf("SC_PAGE_SIZE")) * int(os.sysconf("SC_PHYS_PAGES"))
            if total > 0:
                avail = total // 2
        except (OSError, ValueError, AttributeError):
            pass
    else:
        try:
            with open("/proc/meminfo", encoding="utf-8") as fh:
                for line in fh:
                    if line.startswith("MemAvailable:"):
                        avail = int(line.split()[1]) * 1024
                        break
        except OSError:
            pass
        # Respect container cgroup v2/v1 memory limit when running inside Docker/K8s
        for lim_path, cur_path in (
            ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory.current"),
            ("/sys/fs/cgroup/memory/memory.limit_in_bytes", "/sys/fs/cgroup/memory/memory.usage_in_bytes"),
        ):
            try:
                raw_lim = Path(lim_path).read_text(encoding="utf-8").strip()
                if raw_lim != "max":
                    lim = int(raw_lim)
                    if 0 < lim < (1 << 58):
                        cur = int(Path(cur_path).read_text(encoding="utf-8").strip())
                        cg_avail = max(0, lim - cur)
                        avail = cg_avail if avail is None else min(avail, cg_avail)
                        break
            except (OSError, ValueError):
                continue
    return avail if avail is not None else 16 * (1024**3)


def _available_gpu_vram_bytes(device: torch.device) -> int:
    if device.type != "cuda" or not torch.cuda.is_available():
        return 0
    cap_b = int(effective_gpu_vram_gb(device) * (1024**3))
    try:
        free_b, _ = torch.cuda.mem_get_info(device)
        return min(int(free_b), cap_b)
    except Exception:
        return 0


def _kv_cache_plan(
    model: ThinkcatModel,
    n_rows: int,
    n_cols: int,
    n_members: int,
    *,
    device: torch.device | None = None,
    num_classes: int | None = None,
) -> tuple[bool, bool]:
    """Return ``(use_kv, offload_to_cpu)`` dynamically sized to current free GPU VRAM & host RAM.

    Tiers:
      1. GPU-resident: total KV-cache fits within 25% of free VRAM (capped at 4 GiB) -> ``(True, False)``.
      2. CPU-offloaded: single member fits within 30% of free VRAM AND total fits within 20% of
         available host/cgroup RAM (capped at 16 GiB) -> ``(True, True)``.
      3. Uncached streaming: exceeds either budget -> ``(False, False)`` (zero persistent cache RAM/VRAM).
    """
    per_member = estimate_member_kv_bytes(model, n_rows, n_cols, num_classes=num_classes)
    total_bytes = per_member * max(1, int(n_members))

    dev = device if device is not None else torch.device("cpu")
    avail_ram = _available_host_ram_bytes()
    cpu_budget = min(int(avail_ram * 0.20), 16 * (1024**3))

    if dev.type == "cuda":
        free_vram = _available_gpu_vram_bytes(dev)
        gpu_resident_budget = min(int(free_vram * 0.25), 4 * (1024**3))
        gpu_single_budget = int(free_vram * 0.30)
        if total_bytes <= gpu_resident_budget:
            return True, False
        if per_member <= gpu_single_budget and total_bytes <= cpu_budget:
            return True, True
        return False, False

    if total_bytes <= cpu_budget:
        return True, False
    return False, False


def _group_chunk_cap(
    n_rows: int,
    n_cols: int,
    num_classes: int,
    max_features: int | None,
    cat_mode: str,
    group: str = "orig",
    *,
    max_num_classes: int = 10,
) -> int:
    """Return coupled-transform group chunk cap (4 for freq/svd, wide unselected, or heavy ECOC; else 8)."""
    is_heavy_ecoc = (num_classes > max_num_classes) and (n_rows * num_classes > 800_000)
    is_wide_unselected = (max_features is None or max_features > 2000) and (n_cols > 2000)
    wide_cap = 4 if (is_heavy_ecoc or is_wide_unselected) else 8
    return min(4, wide_cap) if (cat_mode == "freq" or group == "svd") else wide_cap


class _BaseThinkcatEstimator(BaseEstimator):
    """Shared lifecycle, device placement, and checkpoint loading for Thinkcat estimators."""

    _task_type: Literal["classification", "regression"]

    def __init__(
        self,
        *,
        size: ModelSize = "small",
        mode: InferenceMode | None = None,
        n_estimators: int | None = None,
        max_context: int | None = 200_000,
        max_features: MaxFeaturesMode = "auto",
        use_kv_cache: bool = True,
        precision: PrecisionMode = "auto",
        device: str | torch.device | Sequence[str | torch.device] | None = "auto",
        random_state: int = 0,
        categorical_indices: list[int] | tuple[int, ...] | None = None,
        parse_datetime: bool = True,
        drop_id_columns: bool = False,
        checkpoint_path: str | Path | None = None,
        repo_id: str = DEFAULT_HF_REPO,
        revision: str = DEFAULT_HF_REVISION,
        local_files_only: bool = False,
        model: ThinkcatModel | None = None,
    ) -> None:
        """Initialize a zero-shot Thinkcat estimator.

        Args:
            size: Pretrained backbone size (currently ``"small"``).
            mode: Convenience ensemble-size preset: ``"default"`` (16 members) or ``"fast"``
                (8 members, ~2x faster). Mutually exclusive with ``n_estimators``.
            n_estimators: Explicit number of ensemble members (``>= 1``). Mutually exclusive
                with ``mode``; defaults to 16 when both are ``None``.
            max_context: Maximum context rows per ensemble member (default ``200_000``). Larger
                training tables use cyclic subsampling without replacement; ``None`` disables
                the cap.
            max_features: Per-member feature cap for original-space views: ``"auto"`` (default),
                a positive ``int``, or ``None``. Under ``"auto"``, tables with ``<= 500`` columns
                keep all columns, while wider tables scale adaptively with ``>= 4x`` Latin-square
                coverage within memory/compute budgets (downshifting automatically on ``< 36 GiB``
                GPUs). Passing ``None`` retains all columns on original-space members; SVD views
                always fit TruncatedSVD on all columns while capping the concatenated SVD view
                fed into the backbone at ``min(500, max_features)`` (``500`` when ``None``).
            use_kv_cache: Whether to record and reuse attention Key-Value (KV) caches across
                ``predict`` calls (automatically selects GPU-resident, CPU-offloaded, or
                streaming mode based on available memory).
            precision: Inference numerical precision (``"auto"``, ``"fp16"``, ``"bf16"``, or
                ``"fp32"``). ``"auto"`` uses ``fp16`` on CUDA with automatic overflow fallback.
            device: Target execution device(s): ``"auto"``, ``"cpu"``, ``"cuda"``, ``"cuda:0"``,
                ``"cuda:all"``, comma-separated GPU list, or a sequence of devices.
            random_state: Seed controlling ensemble view permutations, subsampling, and ECOC
                codebooks.
            categorical_indices: Optional 0-based column indices to treat explicitly as
                categorical (useful for integer-coded NumPy arrays).
            parse_datetime: Whether to detect datetime columns and expand them into continuous
                elapsed time plus cyclical calendar features.
            drop_id_columns: Whether to drop pure row-identifier columns (zero nulls, 100%
                unique values, and ID-like names or monotonic integer sequences).
            checkpoint_path: Optional local ``.safetensors`` path, bypassing Hugging Face Hub.
            repo_id: Hugging Face Hub repository ID used when ``checkpoint_path`` is ``None``.
            revision: Pinned Hub revision (tag or commit SHA) for reproducible weight downloads.
            local_files_only: If ``True``, resolve weights only from the local Hugging Face cache.
            model: Optional pre-instantiated :class:`ThinkcatModel` (mainly for testing or custom
                weight management); bypasses checkpoint loading when provided.
        """
        self.size = size
        self.mode = mode
        self.n_estimators = n_estimators
        self.max_context = max_context
        self.max_features = max_features
        self.use_kv_cache = use_kv_cache
        self.precision = precision
        self.device = device
        self.random_state = random_state
        self.categorical_indices = categorical_indices
        self.parse_datetime = parse_datetime
        self.drop_id_columns = drop_id_columns
        self.checkpoint_path = checkpoint_path
        self.repo_id = repo_id
        self.revision = revision
        self.local_files_only = local_files_only
        self.model = model

    def _resolve_n_estimators(self) -> int:
        if self.mode is not None:
            if not isinstance(self.mode, str) or self.mode not in MODE_N_ESTIMATORS:
                supported = ", ".join(repr(k) for k in MODE_N_ESTIMATORS)
                raise ValueError(f"Unsupported mode={self.mode!r}; expected one of: {supported}, or None")
            if self.n_estimators is not None:
                raise ValueError("Specify either mode or n_estimators, not both")
        if self.n_estimators is not None:
            n = int(self.n_estimators)
        else:
            n = MODE_N_ESTIMATORS[self.mode or "default"]
        if n < 1:
            raise ValueError("n_estimators must be >= 1")
        return n

    def _resolve_model(self) -> tuple[ThinkcatModel, torch.device]:
        devices = resolve_devices(self.device)
        target_dev = devices[0]
        if self.model is not None:
            if self.model.config.task_type != self._task_type:
                raise ValueError(
                    f"Provided model has task_type={self.model.config.task_type!r}, "
                    f"expected {self._task_type!r}"
                )
            mdl = self.model.to(target_dev).eval()
        else:
            mdl = load_pretrained_model(
                self._task_type,
                size=self.size,
                device=target_dev,
                checkpoint_path=self.checkpoint_path,
                repo_id=self.repo_id,
                revision=self.revision,
                local_files_only=self.local_files_only,
            )
        self._devices_ = devices
        self._models_by_device_: dict[str, ThinkcatModel] = {str(target_dev): mdl}
        return mdl, target_dev

    def _ensure_device_models(self) -> list[tuple[torch.device, ThinkcatModel]]:
        """Replicate the model onto all configured worker GPUs lazily."""
        cache = self._models_by_device_
        pairs: list[tuple[torch.device, ThinkcatModel]] = []
        for dev in self._devices_:
            key = str(dev)
            mdl = cache.get(key)
            if mdl is None:
                mdl = copy.deepcopy(self._model_).to(dev).eval()
                cache[key] = mdl
            pairs.append((dev, mdl))
        return pairs

    def _lpt_member_order(self, plan_members: Sequence[Any], members: Sequence[PreparedMember]) -> list[int]:
        """Largest-Processing-Time-First (LPT) order for multi-GPU member scheduling."""
        return sorted(
            range(len(members)),
            key=lambda i: (
                -(int(members[i].x_ctx.shape[0]) * int(members[i].x_ctx.shape[1]) * (2 if plan_members[i].group == "svd" else 1)),
                i,
            ),
        )

    def _prepare_table_and_model(
        self,
        df_raw: pd.DataFrame,
        n_est: int,
    ) -> tuple[pd.DataFrame, list[int] | None, ThinkcatModel, torch.device, int | None]:
        """Clean table, fit datetime/ID preprocessor, resolve backbone/device, and resolve max_features."""
        df_clean = clean_table(df_raw)
        self.feature_names_in_ = list(df_clean.columns)
        self.n_features_in_ = len(self.feature_names_in_)

        self._table_preprocessor_ = fit_table_preprocessor(
            df_clean,
            parse_datetime=bool(self.parse_datetime),
            drop_id_columns=bool(self.drop_id_columns),
            categorical_indices=self.categorical_indices,
        )
        df_model, effective_cat_indices = self._table_preprocessor_.transform(
            df_clean, categorical_indices=self.categorical_indices
        )

        model, dev = self._resolve_model()
        self._model_ = model
        self._device_ = dev

        n_ctx_eff = (
            min(len(df_model), int(self.max_context))
            if self.max_context is not None
            else len(df_model)
        )
        eff_max_features = resolve_max_features(
            self.max_features,
            n_rows=n_ctx_eff,
            n_cols=df_model.shape[1],
            n_estimators=n_est,
            device=dev,
        )
        self.effective_max_features_ = eff_max_features
        return df_model, effective_cat_indices, model, dev, eff_max_features

    @staticmethod
    def _sample_cyclic_row_indices(
        n_tr: int,
        n_members: int,
        max_ctx: int,
        chunk_seed: int,
        y_base: np.ndarray,
        num_classes: int | None,
    ) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """Draw disjoint cyclic row subsets for >max_context tables, preserving all classes if needed."""
        cpu_gen = torch.Generator().manual_seed(int(chunk_seed))
        num_repeats = (n_members * max_ctx + n_tr - 1) // n_tr
        perm = (
            torch.cat([torch.randperm(n_tr, generator=cpu_gen) for _ in range(num_repeats)])[
                : n_members * max_ctx
            ]
            .reshape(n_members, max_ctx)
            .numpy()
        )
        if num_classes is None:
            sub_indices = [perm[m_idx] for m_idx in range(n_members)]
            return sub_indices, [y_base[idx] for idx in sub_indices]

        sub_indices = []
        y_subs: list[np.ndarray] = []
        all_cls = np.arange(num_classes, dtype=np.int64)
        for m_idx in range(n_members):
            sub_idx = perm[m_idx].copy()
            y_sub = y_base[sub_idx]
            present, present_counts = np.unique(y_sub, return_counts=True)
            if len(present) < num_classes:
                missing = np.setdiff1d(all_cls, present)
                rng_fix = np.random.default_rng(int(chunk_seed) + m_idx * 9973)
                count_map = {int(c): int(cnt) for c, cnt in zip(present, present_counts, strict=True)}
                cursor = 0
                for mc in missing:
                    cand = np.where(y_base == mc)[0]
                    if len(cand) > 0:
                        while cursor < len(sub_idx) and count_map.get(int(y_sub[cursor]), 0) <= 1:
                            cursor += 1
                        if cursor >= len(sub_idx):
                            break
                        old_c = int(y_sub[cursor])
                        count_map[old_c] -= 1
                        sub_idx[cursor] = int(rng_fix.choice(cand))
                        y_sub[cursor] = int(mc)
                        count_map[int(mc)] = count_map.get(int(mc), 0) + 1
                        cursor += 1
            sub_indices.append(sub_idx)
            y_subs.append(y_sub)
        return sub_indices, y_subs

    def _fit_members_from_plan(
        self,
        df_model: pd.DataFrame,
        effective_cat_indices: list[int] | None,
        y_base: np.ndarray,
        *,
        plan: Any,
        model: ThinkcatModel,
        dev: torch.device,
        eff_max_features: int | None,
        num_classes: int | None,
        ecoc: ECOC | None,
    ) -> list[PreparedMember]:
        """Fit grouped member transforms, build PreparedMember entries, and optionally record KV caches."""
        has_svd = any(m.group == "svd" for m in plan.members)
        svd_state = (
            fit_svd_state(df_model, seed=int(self.random_state) + 77, max_features=eff_max_features)
            if has_svd
            else None
        )

        # Group members by (group, cat_mode) so each group shares one coupled torch.Generator stream
        group_order: list[tuple[str, str]] = []
        grouped_specs: dict[tuple[str, str], list[Any]] = {}
        for spec in plan.members:
            g_key = (spec.group, spec.cat_mode)
            if g_key not in grouped_specs:
                group_order.append(g_key)
                grouped_specs[g_key] = []
            grouped_specs[g_key].append(spec)

        group_seeds = {
            ("orig", "common_rand"): int(self.random_state),
            ("orig", "val"): int(self.random_state) + 3001,
            ("orig", "freq"): int(self.random_state) + 4001,
            ("svd", "common_rand"): int(self.random_state) + 9001,
        }

        kv_enabled = bool(self.use_kv_cache)
        members_by_index: dict[int, PreparedMember] = {}

        for g_key in group_order:
            specs = grouped_specs[g_key]
            g_seed = group_seeds.get(g_key, int(self.random_state))
            use_svd = svd_state if (g_key[0] == "svd" and svd_state is not None) else None
            chunk_cap = _group_chunk_cap(
                len(df_model),
                df_model.shape[1],
                num_classes or 0,
                eff_max_features,
                g_key[1],
                group=g_key[0],
                max_num_classes=model.config.max_num_classes,
            )
            chunk_stride = 10000 if g_key[0] == "svd" else 1009

            for chunk_idx, start in enumerate(range(0, len(specs), chunk_cap)):
                chunk_specs = specs[start : start + chunk_cap]
                chunk_seed = g_seed + chunk_idx * chunk_stride

                if self.max_context is None or len(df_model) <= self.max_context:
                    sub_indices = None
                    y_subs = [y_base] * len(chunk_specs)
                else:
                    sub_indices, y_subs = self._sample_cyclic_row_indices(
                        len(df_model), len(chunk_specs), int(self.max_context), chunk_seed, y_base, num_classes
                    )

                fitted_group, class_shifts, flip_targets = fit_group_transforms(
                    df_model,
                    num_slots=[s.num_slot for s in chunk_specs],
                    cat_mode=g_key[1],  # type: ignore[arg-type]
                    group_seed=chunk_seed,
                    device=dev,
                    task_type=self._task_type,
                    num_classes=num_classes,
                    max_features=eff_max_features,
                    categorical_indices=effective_cat_indices,
                    svd_state=use_svd,
                    row_indices_per_member=sub_indices,
                )

                for spec, (fitted_tf, x_ctx, x_preclip_ctx, cat_mask), c_shift, flip_y, y_sub in zip(
                    chunk_specs, fitted_group, class_shifts, flip_targets, y_subs, strict=True
                ):
                    if num_classes is not None:
                        y_ctx = ((y_sub - c_shift) % num_classes).astype(np.int64)
                        member = PreparedMember(
                            transform=fitted_tf,
                            x_ctx=x_ctx,
                            x_preclip_ctx=x_preclip_ctx,
                            cat_mask=cat_mask,
                            y_ctx=y_ctx,
                            class_shift=c_shift,
                        )
                    else:
                        y_ctx = (-y_sub if flip_y else y_sub).astype(np.float32)
                        member = PreparedMember(
                            transform=fitted_tf,
                            x_ctx=x_ctx,
                            x_preclip_ctx=x_preclip_ctx,
                            cat_mask=cat_mask,
                            y_ctx=y_ctx,
                            flip_target=flip_y,
                        )

                    if kv_enabled:
                        use_kv_mem, offload_kv = _kv_cache_plan(
                            model,
                            len(y_sub),
                            x_ctx.shape[1],
                            len(plan.members),
                            device=dev,
                            num_classes=num_classes,
                        )
                        if not use_kv_mem:
                            kv_enabled = False
                        else:
                            ok = record_member_kv_cache(
                                model,
                                member,
                                device=dev,
                                precision=self.precision,
                                num_classes=num_classes,
                                seed=spec.seed,
                                ecoc=ecoc,
                                offload_to_cpu=offload_kv,
                            )
                            if not ok:
                                kv_enabled = False
                    members_by_index[spec.index] = member

        return [members_by_index[s.index] for s in plan.members]

    def _run_members_on_devices(self, run_one_fn: Any) -> np.ndarray:
        """Execute ``run_one_fn(idx, dev, mdl)`` across one device or a multi-GPU LPT worker pool."""
        plan_members = self.ensemble_plan_.members
        members = self._members_
        dev_models = self._ensure_device_models()
        if len(dev_models) <= 1:
            dev0, mdl0 = dev_models[0]
            return np.stack([run_one_fn(i, dev0, mdl0) for i in range(len(members))], axis=0)

        gpu_pool: queue.Queue[tuple[torch.device, ThinkcatModel]] = queue.Queue()
        for pair in dev_models:
            gpu_pool.put(pair)
        results: list[np.ndarray | None] = [None] * len(members)
        order = self._lpt_member_order(plan_members, members)

        def _worker(idx: int) -> None:
            dev, mdl = gpu_pool.get()
            try:
                results[idx] = run_one_fn(idx, dev, mdl)
            finally:
                gpu_pool.put((dev, mdl))

        with ThreadPoolExecutor(max_workers=len(dev_models)) as ex:
            futs = [ex.submit(_worker, idx) for idx in order]
            for fut in futs:
                fut.result()
        return np.stack([r for r in results if r is not None], axis=0)

    def clear_cache(self) -> None:
        """Release any stored KV-cache tensors and auxiliary multi-GPU model replicas."""
        members = getattr(self, "_members_", None)
        if members:
            for m in members:
                m.kv_cache = None
                m.kv_amp_dtype = None
                m.kv_offloaded = False
        cache: dict[str, ThinkcatModel] | None = getattr(self, "_models_by_device_", None)
        primary_key = str(getattr(self, "_device_", ""))
        if cache:
            for k in list(cache.keys()):
                if k != primary_key:
                    del cache[k]
        if torch.cuda.is_available():
            for dev in getattr(self, "_devices_", []):
                if dev.type == "cuda":
                    with torch.cuda.device(dev):
                        torch.cuda.empty_cache()
            torch.cuda.empty_cache()
        if any(dev.type == "mps" for dev in getattr(self, "_devices_", [])):
            if hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
                torch.mps.empty_cache()


class ThinkcatClassifier(ClassifierMixin, _BaseThinkcatEstimator):
    """Zero-shot in-context tabular classifier powered by Thinkcat.

    Pretrained weights remain frozen at inference time: ``fit(X, y)`` performs zero gradient
    updates—it only preprocesses the training table, encodes it as in-context examples, and
    optionally records reusable attention KV caches. ``predict`` / ``predict_proba`` then
    score query rows in a single forward pass with 16 ensemble members by default (3-state
    MP-2D RMT spectral gating, heterogeneous categorical views, multi-scale Log-KDE readout,
    and automatic ECOC encoding for >10 classes).

    Args:
        size: Pretrained backbone size (default ``"small"``).
        mode: Preset ensemble size: ``"default"`` (16 members) or ``"fast"`` (8 members).
            Mutually exclusive with ``n_estimators``.
        n_estimators: Explicit ensemble size (``>= 1``). Mutually exclusive with ``mode``.
        max_context: Max training rows per ensemble member (default ``200_000``; ``None`` for no cap).
        max_features: Per-member feature cap for original views: ``"auto"`` (default), positive
            ``int``, or ``None`` (keep all original columns; SVD views always fit on all columns
            and cap their concatenated input at ``min(500, max_features)``, or ``500`` for ``None``).
        use_kv_cache: Record and reuse attention KV caches across predictions (default ``True``).
        precision: Inference precision (``"auto"``, ``"fp16"``, ``"bf16"``, or ``"fp32"``).
        device: Target device(s), e.g. ``"auto"``, ``"cpu"``, ``"cuda:0"``, or ``"cuda:all"``.
        random_state: Random seed for ensemble views, subsampling, and ECOC codebooks.
        categorical_indices: Optional 0-based indices of categorical columns in array inputs.
        parse_datetime: Expand detected datetime columns into numeric calendar features.
        drop_id_columns: Drop detected pure row-identifier columns (default ``False``).
        checkpoint_path: Local ``.safetensors`` checkpoint path (skips Hub download).
        repo_id: Hugging Face Hub repository ID.
        revision: Pinned Hub revision tag or commit SHA.
        local_files_only: Load weights only from local cache without network access.
        model: Optional pre-loaded :class:`ThinkcatModel` instance.
    """

    _task_type = "classification"

    def fit(self, X: Any, y: Any) -> ThinkcatClassifier:
        """Encode the training table as in-context memory (zero gradient updates) and optionally cache KV."""
        n_est = self._resolve_n_estimators()
        df_raw = as_dataframe(X)
        y_arr = np.asarray(y).reshape(-1)
        if len(df_raw) != len(y_arr):
            raise ValueError(f"X has {len(df_raw)} rows, but y has {len(y_arr)}")
        if len(df_raw) == 0:
            raise ValueError("Cannot fit on an empty dataset")

        classes, y_inv = np.unique(y_arr, return_inverse=True)
        if len(classes) < 2:
            raise ValueError("ThinkcatClassifier requires at least 2 distinct classes in y")
        if self.max_context is not None:
            if int(self.max_context) < 1:
                raise ValueError(f"max_context must be >= 1, got {self.max_context!r}")
            if int(self.max_context) < len(classes):
                raise ValueError(
                    f"max_context={self.max_context} must be at least the number of classes ({len(classes)})"
                )

        self.classes_ = classes
        df_model, effective_cat_indices, model, dev, eff_max_features = self._prepare_table_and_model(df_raw, n_est)
        self._ecoc_ = ECOC(max_classes=model.config.max_num_classes)

        plan = build_classification_plan(
            df_model,
            n_estimators=n_est,
            random_state=int(self.random_state),
        )
        self.ensemble_plan_ = plan
        self._members_ = self._fit_members_from_plan(
            df_model,
            effective_cat_indices,
            y_inv,
            plan=plan,
            model=model,
            dev=dev,
            eff_max_features=eff_max_features,
            num_classes=len(classes),
            ecoc=self._ecoc_,
        )
        return self

    def _predict_all_members(self, X: Any) -> np.ndarray:
        check_is_fitted(self, ("classes_", "_members_", "_model_"))
        df_q_raw = clean_table(as_dataframe(X, columns=self.feature_names_in_))
        df_q, _ = self._table_preprocessor_.transform(df_q_raw)
        n_cls = len(self.classes_)
        plan_members = self.ensemble_plan_.members
        members = self._members_
        stream_kv = bool(self.use_kv_cache)

        def _run_one(idx: int, dev: torch.device, mdl: ThinkcatModel) -> np.ndarray:
            if dev.type == "cuda" and dev.index is not None:
                torch.cuda.set_device(dev)
            spec = plan_members[idx]
            member = members[idx]
            x_q, x_preclip_q, _ = member.transform.transform(df_q)
            raw = predict_member(
                mdl,
                member,
                x_q,
                x_preclip_q,
                device=dev,
                precision=self.precision,
                num_classes=n_cls,
                seed=spec.seed,
                ecoc=self._ecoc_,
                streaming_kv_cache=stream_kv,
            )
            if member.class_shift:
                raw = np.roll(raw, member.class_shift, axis=-1)
            return raw

        return self._run_members_on_devices(_run_one)  # [E, N, K]

    def predict_proba(self, X: Any) -> np.ndarray:
        """Predict class probabilities of shape ``(n_samples, n_classes)``."""
        member_logits = self._predict_all_members(X)
        probs, _ = aggregate_classification(member_logits, self.ensemble_plan_)
        return probs

    def predict_logits(self, X: Any) -> np.ndarray:
        """Predict combined centered ensemble logits of shape ``(n_samples, n_classes)``."""
        member_logits = self._predict_all_members(X)
        _, logits = aggregate_classification(member_logits, self.ensemble_plan_)
        return logits

    def predict(self, X: Any) -> np.ndarray:
        """Predict class labels of shape ``(n_samples,)``."""
        probs = self.predict_proba(X)
        return self.classes_[np.argmax(probs, axis=1)]


class ThinkcatRegressor(RegressorMixin, _BaseThinkcatEstimator):
    """Zero-shot in-context tabular regressor powered by Thinkcat.

    Pretrained weights remain frozen at inference time: ``fit(X, y)`` performs zero gradient
    updates—it only preprocesses the training table, encodes it as in-context examples, and
    optionally records reusable attention KV caches. ``predict`` then produces point estimates
    (``"mean"``, ``"median"``) or calibrated 999-quantile predictive distributions via the
    monotone multi-scale Kriging head.

    Args:
        size: Pretrained backbone size (default ``"small"``).
        mode: Preset ensemble size: ``"default"`` (16 members) or ``"fast"`` (8 members).
            Mutually exclusive with ``n_estimators``.
        n_estimators: Explicit ensemble size (``>= 1``). Mutually exclusive with ``mode``.
        max_context: Max training rows per ensemble member (default ``200_000``; ``None`` for no cap).
        max_features: Per-member feature cap for original views: ``"auto"`` (default), positive
            ``int``, or ``None`` (keep all original columns; SVD views always fit on all columns
            and cap their concatenated input at ``min(500, max_features)``, or ``500`` for ``None``).
        use_kv_cache: Record and reuse attention KV caches across predictions (default ``True``).
        precision: Inference precision (``"auto"``, ``"fp16"``, ``"bf16"``, or ``"fp32"``).
        device: Target device(s), e.g. ``"auto"``, ``"cpu"``, ``"cuda:0"``, or ``"cuda:all"``.
        random_state: Random seed for ensemble views and subsampling.
        categorical_indices: Optional 0-based indices of categorical columns in array inputs.
        parse_datetime: Expand detected datetime columns into numeric calendar features.
        drop_id_columns: Drop detected pure row-identifier columns (default ``False``).
        checkpoint_path: Local ``.safetensors`` checkpoint path (skips Hub download).
        repo_id: Hugging Face Hub repository ID.
        revision: Pinned Hub revision tag or commit SHA.
        local_files_only: Load weights only from local cache without network access.
        model: Optional pre-loaded :class:`ThinkcatModel` instance.
    """

    _task_type = "regression"

    def fit(self, X: Any, y: Any) -> ThinkcatRegressor:
        """Encode the training table as in-context memory (zero gradient updates) and optionally cache KV."""
        n_est = self._resolve_n_estimators()
        df_raw = as_dataframe(X)
        y_arr = np.asarray(y, dtype=np.float64).reshape(-1)
        if len(df_raw) != len(y_arr):
            raise ValueError(f"X has {len(df_raw)} rows, but y has {len(y_arr)}")
        if len(df_raw) == 0:
            raise ValueError("Cannot fit on an empty dataset")
        if not np.isfinite(y_arr).all():
            raise ValueError("Regression target y must contain only finite values")
        if self.max_context is not None and int(self.max_context) < 1:
            raise ValueError(f"max_context must be >= 1, got {self.max_context!r}")

        df_model, effective_cat_indices, model, dev, eff_max_features = self._prepare_table_and_model(df_raw, n_est)

        y_mean = float(np.mean(y_arr))
        y_std = float(np.std(y_arr, ddof=0)) if len(y_arr) > 1 else 1.0
        if not np.isfinite(y_std) or y_std <= 1e-12:
            y_std = 1.0
        self._target_mean_ = y_mean
        self._target_std_ = y_std
        y_norm = ((y_arr - y_mean) / y_std).astype(np.float32)

        plan = build_regression_plan(
            df_model,
            n_estimators=n_est,
            random_state=int(self.random_state),
        )
        self.ensemble_plan_ = plan
        self._members_ = self._fit_members_from_plan(
            df_model,
            effective_cat_indices,
            y_norm,
            plan=plan,
            model=model,
            dev=dev,
            eff_max_features=eff_max_features,
            num_classes=None,
            ecoc=None,
        )
        return self

    def _predict_member_quantiles(self, X: Any) -> np.ndarray:
        check_is_fitted(self, ("_members_", "_model_", "_target_mean_", "_target_std_"))
        df_q_raw = clean_table(as_dataframe(X, columns=self.feature_names_in_))
        df_q, _ = self._table_preprocessor_.transform(df_q_raw)
        plan_members = self.ensemble_plan_.members
        members = self._members_
        stream_kv = bool(self.use_kv_cache)

        def _run_one(idx: int, dev: torch.device, mdl: ThinkcatModel) -> np.ndarray:
            if dev.type == "cuda" and dev.index is not None:
                torch.cuda.set_device(dev)
            spec = plan_members[idx]
            member = members[idx]
            x_q, x_preclip_q, _ = member.transform.transform(df_q)
            q_raw = predict_member(
                mdl,
                member,
                x_q,
                x_preclip_q,
                device=dev,
                precision=self.precision,
                num_classes=None,
                seed=spec.seed,
                ecoc=None,
                streaming_kv_cache=stream_kv,
            )
            if member.flip_target:
                q_raw = -q_raw[..., ::-1].copy()
            return q_raw

        return self._run_members_on_devices(_run_one)  # [E, N, 999] in normalized target space

    def _predict_native_quantiles(self, X: Any) -> np.ndarray:
        stacked = self._predict_member_quantiles(X)
        agg = aggregate_regression_quantiles(stacked, plan=self.ensemble_plan_)
        return agg * self._target_std_ + self._target_mean_

    def predict(
        self,
        X: Any,
        *,
        output_type: RegressionOutputType = "mean",
        quantiles: list[float] | np.ndarray | None = None,
    ) -> np.ndarray:
        """Predict point estimates or predictive quantiles in the original target scale.

        Args:
            X: Query features (DataFrame or 2D array-like).
            output_type: ``"mean"`` (default), ``"median"``, ``"quantiles"``, or ``"raw"`` (999 levels).
            quantiles: Required probabilities in ``(0, 1)`` when ``output_type="quantiles"``.
        """
        if output_type == "mean":
            stacked = self._predict_member_quantiles(X)
            point = aggregate_regression_point(stacked, plan=self.ensemble_plan_)
            return point * self._target_std_ + self._target_mean_
        if output_type == "median":
            median_idx = self._model_.config.num_quantiles // 2
            return self._predict_native_quantiles(X)[:, median_idx]
        if output_type == "raw":
            return self._predict_native_quantiles(X)
        if output_type == "quantiles":
            if quantiles is None:
                raise ValueError("quantiles must be provided when output_type='quantiles'")
            return interpolate_quantiles(self._predict_native_quantiles(X), quantiles)
        raise ValueError(
            f"Unsupported output_type={output_type!r}; expected 'mean', 'median', 'quantiles', or 'raw'"
        )
