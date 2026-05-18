"""
General utility helpers for training and evaluation scripts.

This module holds small, well-documented helpers that are used across the
project to keep runner scripts concise and scheduler-friendly. Helpers here
cover precision selection, device detection, run directory creation,
logging setup, config snapshotting, peak-memory helpers and simple
environment flag parsing.

These functions are intentionally small and side-effect free where possible
so they can be tested independently.
"""

from __future__ import annotations

import logging
import os
import signal
from dataclasses import asdict, is_dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable

import torch
import yaml


def resolve_precision(precision: str = "auto") -> tuple[torch.dtype, bool]:
    """Return (autocast_dtype, use_grad_scaler) based on runtime/device support."""
    # If CUDA is not available, use full precision on CPU and no scaler.
    if not torch.cuda.is_available():
        return torch.float32, False

    if precision == "bf16":
        return torch.bfloat16, False
    if precision == "fp16":
        return torch.float16, True

    # Auto policy required by the spec: prefer bf16, fallback to fp16.
    if torch.cuda.is_bf16_supported():
        return torch.bfloat16, False
    return torch.float16, True


def get_device() -> torch.device:
    """Return active training device."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def make_run_dir(base_output_dir: str, run_name: str, model_type: str, stage: str) -> Path:
    """Create deterministic, timestamped run directory."""
    # Use a human-readable timestamp to keep run dirs ordered and identifiable.
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path(base_output_dir) / f"{model_type}_{stage}_{run_name}_{timestamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    return run_dir


def setup_logging(run_dir: Path, logger_name: str = "train") -> logging.Logger:
    """Log to both stdout and file for scheduler-friendly execution."""
    logger = logging.getLogger(logger_name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    file_handler = logging.FileHandler(run_dir / "logs.txt")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    return logger


def save_config_snapshot(cfg: object, run_dir: Path) -> None:
    """Persist resolved config in the run directory for reproducibility."""
    # Accept either a dataclass instance or a plain dictionary-like object.
    if is_dataclass(cfg):
        payload = asdict(cfg)
    else:
        payload = cfg

    # Write a human-readable YAML snapshot for later inspection and to
    # guarantee reproducibility of the run configuration.
    with (run_dir / "config.yaml").open("w", encoding="utf-8") as f:
        yaml.safe_dump(payload, f, sort_keys=False)


def get_peak_memory_mb() -> float:
    """Return CUDA peak memory usage in MB, or 0 on CPU runs."""
    if not torch.cuda.is_available():
        return 0.0
    return torch.cuda.max_memory_allocated() / (1024 * 1024)


def reset_peak_memory() -> None:
    """Reset CUDA peak memory stats between evaluation windows."""
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def install_signal_handlers(on_signal: Callable[[], None]) -> None:
    """Install SIGINT/SIGTERM handlers to allow clean checkpoint writes."""

    def _handler(signum: int, _frame: object) -> None:
        _ = signum
        on_signal()

    signal.signal(signal.SIGINT, _handler)
    signal.signal(signal.SIGTERM, _handler)


def env_flag(name: str, default: bool = False) -> bool:
    """Read a boolean environment variable."""
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}
