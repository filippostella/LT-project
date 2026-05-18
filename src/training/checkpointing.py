"""
Checkpoint save/load helpers with atomic writes.

Small utility to ensure that checkpoints are written atomically (write to a
temporary file then rename) which prevents corrupted partial checkpoints if
the job is interrupted while writing. The load helper is a thin wrapper
that raises a clear error if the checkpoint is missing.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch


def save_checkpoint(path: str | Path, payload: dict[str, Any]) -> None:
    """Save checkpoint atomically to avoid partial files on interruption."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp_path)
    tmp_path.replace(path)


def load_checkpoint(path: str | Path, map_location: str | torch.device = "cpu") -> dict[str, Any]:
    """Load a checkpoint file."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    # Our checkpoints contain optimizer/scheduler/RNG Python objects, not only
    # tensor weights. PyTorch >=2.6 defaults to weights_only=True, which breaks
    # loading this full training state unless explicitly disabled.
    return torch.load(path, map_location=map_location, weights_only=False)
