"""Checkpoint resolution and safetensors loading for Thinkcat."""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import suppress
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file

from .config import MODEL_KWARGS, ModelSize, TaskType, ThinkcatConfig
from .model import ThinkcatModel

# Default Hugging Face Hub repository and pinned checkpoint revision.
DEFAULT_HF_REPO = "Thinkcat-Labs/Thinkcat"
DEFAULT_HF_REVISION = "v1.0.0"

# Sizes that currently have hosted weights on the Hub.
HOSTED_SIZES: frozenset[str] = frozenset({"small"})


def _normalize_cuda_device(dev: torch.device) -> torch.device:
    if dev.type == "cuda" and dev.index is None:
        idx = torch.cuda.current_device() if torch.cuda.is_available() else 0
        return torch.device("cuda", idx)
    return dev


def resolve_device(
    device: str | torch.device | Sequence[str | torch.device] | None = "auto",
) -> torch.device:
    """Resolve 'auto', None, or a single/multi-device spec into the primary torch.device."""
    if isinstance(device, torch.device):
        return _normalize_cuda_device(device)
    if isinstance(device, list | tuple):
        return resolve_device(device[0]) if len(device) > 0 else resolve_device("auto")
    if device is None or str(device).strip().lower() == "auto":
        if torch.cuda.is_available():
            return _normalize_cuda_device(torch.device("cuda"))
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    spec = str(device).strip()
    low = spec.lower()
    if low in ("cuda:all", "all"):
        return torch.device("cuda:0") if torch.cuda.is_available() else resolve_device("auto")
    if "," in spec:
        first = next((p.strip() for p in spec.split(",") if p.strip()), "auto")
        return resolve_device(first)
    return _normalize_cuda_device(torch.device(spec))


def resolve_devices(
    device: str | torch.device | Sequence[str | torch.device] | None = "auto",
) -> list[torch.device]:
    """Resolve a single or multi-GPU device spec into a deduplicated list of torch.devices.

    Supports ``"auto"``, single device strings (``"cuda:0"``, ``"cpu"``), ``"cuda:all"``
    (all visible CUDA GPUs), comma-separated specs (``"cuda:0,cuda:1"``), or sequences of
    devices (``["cuda:0", "cuda:1"]``).
    """
    if isinstance(device, list | tuple):
        if len(device) == 0:
            return [resolve_device("auto")]
        raw_list = [resolve_device(d) for d in device]
    elif isinstance(device, str):
        spec = device.strip()
        low = spec.lower()
        if low in ("cuda:all", "all"):
            if torch.cuda.is_available() and torch.cuda.device_count() > 0:
                raw_list = [torch.device(f"cuda:{i}") for i in range(torch.cuda.device_count())]
            else:
                raw_list = [resolve_device("auto")]
        elif "," in spec:
            parts = [p.strip() for p in spec.split(",") if p.strip()]
            raw_list = [resolve_device(p) for p in parts] if parts else [resolve_device("auto")]
        else:
            raw_list = [resolve_device(spec)]
    else:
        raw_list = [resolve_device(device)]

    dedup: list[torch.device] = []
    seen: set[str] = set()
    for d in raw_list:
        key = str(d)
        if key not in seen:
            seen.add(key)
            dedup.append(d)
    return dedup


def checkpoint_filename(size: ModelSize, task: TaskType) -> str:
    stem = "classifier" if task == "classification" else "regressor"
    return f"{size}/{stem}.safetensors"


def _resolve_local_path(path: str | Path, size: ModelSize, task: TaskType) -> Path:
    p = Path(path).expanduser()
    if p.is_file():
        return p
    if p.is_dir():
        stem = "classifier" if task == "classification" else "regressor"
        candidates = (
            p / f"{size}/{stem}.safetensors",
            p / f"{stem}.safetensors",
            p / "model.safetensors",
        )
        for cand in candidates:
            if cand.is_file():
                return cand
        raise FileNotFoundError(
            f"No Thinkcat weights found in directory {p}; expected one of: "
            + ", ".join(str(c.relative_to(p)) for c in candidates)
        )
    raise FileNotFoundError(f"Checkpoint path does not exist: {p}")


def download_checkpoint(
    size: ModelSize,
    task: TaskType,
    *,
    repo_id: str = DEFAULT_HF_REPO,
    revision: str = DEFAULT_HF_REVISION,
    local_files_only: bool = False,
) -> Path:
    """Download and cache a Thinkcat safetensors checkpoint from the Hugging Face Hub."""
    if size not in MODEL_KWARGS:
        raise ValueError(f"Unknown size={size!r}; expected one of {tuple(MODEL_KWARGS)}")
    if size not in HOSTED_SIZES:
        raise ValueError(
            f"Hosted weights for size={size!r} are not published yet "
            f"(available hosted sizes: {sorted(HOSTED_SIZES)}). "
            "Pass checkpoint_path=... to load a local checkpoint."
        )
    try:
        from huggingface_hub import hf_hub_download
        from huggingface_hub import logging as hf_logging
        from huggingface_hub.utils import LocalEntryNotFoundError
    except ImportError as exc:
        raise ImportError(
            "huggingface-hub is required to download checkpoints automatically. "
            "Install it via `pip install huggingface-hub` or pass `checkpoint_path`."
        ) from exc

    # Pull minimal root config.json so Hub download metrics are tracked cleanly.
    if not local_files_only:
        prev = hf_logging.get_verbosity()
        hf_logging.set_verbosity_error()
        with suppress(Exception):
            hf_hub_download(
                repo_id=repo_id,
                filename="config.json",
                revision=revision,
                local_files_only=False,
            )
        hf_logging.set_verbosity(prev)

    filename = checkpoint_filename(size, task)
    try:
        return Path(
            hf_hub_download(
                repo_id=repo_id,
                filename=filename,
                revision=revision,
                local_files_only=True,
            )
        )
    except LocalEntryNotFoundError:
        if local_files_only:
            raise
        return Path(
            hf_hub_download(
                repo_id=repo_id,
                filename=filename,
                revision=revision,
                local_files_only=False,
            )
        )


def read_checkpoint_metadata(weights_path: Path) -> dict[str, str]:
    """Read optional string metadata embedded inside a safetensors header."""
    with safe_open(str(weights_path), framework="pt", device="cpu") as f:
        return dict(f.metadata() or {})


def load_pretrained_model(
    task: TaskType,
    *,
    size: ModelSize = "small",
    device: str | torch.device | None = "auto",
    checkpoint_path: str | Path | None = None,
    repo_id: str = DEFAULT_HF_REPO,
    revision: str = DEFAULT_HF_REVISION,
    local_files_only: bool = False,
) -> ThinkcatModel:
    """Load a pretrained Thinkcat PyTorch model in eval mode.

    Args:
        task: ``"classification"`` or ``"regression"``.
        size: Model size (currently ``"small"``).
        device: Target device (``"auto"``, ``"cpu"``, ``"cuda"``, ``"cuda:0"``, ``"mps"``).
        checkpoint_path: Optional local ``.safetensors`` file or directory. When omitted,
            downloads the pinned checkpoint from Hugging Face Hub.
        repo_id: Hugging Face repository ID when downloading hosted weights.
        revision: Pinned Hub revision (tag or commit SHA).
        local_files_only: If ``True``, use only the local Hugging Face cache.

    Returns:
        An initialized :class:`ThinkcatModel` in evaluation mode on ``device``.
    """
    if task not in ("classification", "regression"):
        raise ValueError("task must be 'classification' or 'regression'")
    if size not in MODEL_KWARGS:
        raise ValueError(f"Unknown size={size!r}; expected one of {tuple(MODEL_KWARGS)}")

    weights_path = (
        _resolve_local_path(checkpoint_path, size, task)
        if checkpoint_path is not None
        else download_checkpoint(
            size,
            task,
            repo_id=repo_id,
            revision=revision,
            local_files_only=local_files_only,
        )
    )

    meta = read_checkpoint_metadata(weights_path)
    meta_task = meta.get("task")
    if meta_task is not None and meta_task != task:
        raise ValueError(
            f"Checkpoint {weights_path} is for task={meta_task!r}, but task={task!r} was requested"
        )
    meta_size = meta.get("size")
    if meta_size is not None and meta_size != size:
        raise ValueError(
            f"Checkpoint {weights_path} is size={meta_size!r}, but size={size!r} was requested"
        )

    target_device = resolve_device(device)
    cfg = ThinkcatConfig.from_size(size=size, task_type=task)
    with torch.device("meta"):
        model = ThinkcatModel(cfg)

    load_device = "mps" if target_device.type == "mps" else str(target_device)
    state_dict = load_file(str(weights_path), device=load_device)
    model.load_state_dict(state_dict, strict=True, assign=True)
    model.eval()
    return model
