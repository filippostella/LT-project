"""
Pooling and normalization helpers for retrieval representations.

This module centralizes small utilities used both in training (contrastive
losses) and evaluation (exporting embeddings + computing similarities).
Keeping pooling and normalization here makes it easy to test and replace
pooling strategies without modifying model code.
"""

from __future__ import annotations

import torch


def masked_mean_pool(token_states: torch.Tensor, attention_mask: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Masked mean pool over token dimension.

    Args:
        token_states: [B, T, D]
        attention_mask: [B, T] with 1 on valid tokens and 0 on padding.
    """
    # Expand mask to token_states shape and compute a safe mean.
    mask = attention_mask.unsqueeze(-1).to(token_states.dtype)
    summed = (token_states * mask).sum(dim=1)
    count = mask.sum(dim=1).clamp_min(eps)
    return summed / count


def masked_mean_pool_matrix(mats: torch.Tensor, attention_mask: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Masked mean pool for per-token matrices.

    Args:
        mats: [B, T, D, D]
        attention_mask: [B, T]
    """
    # Mask and average matrices across the token dimension.
    mask = attention_mask.unsqueeze(-1).unsqueeze(-1).to(mats.dtype)
    summed = (mats * mask).sum(dim=1)
    count = mask.sum(dim=1).clamp_min(eps)
    return summed / count


def l2_normalize(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """L2 normalize the last dimension."""
    norm = torch.linalg.norm(x, dim=-1, keepdim=True).clamp_min(eps)
    return x / norm


def frobenius_normalize(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Frobenius normalize a batch of matrices."""
    norm = torch.linalg.norm(x, dim=(-2, -1), keepdim=True).clamp_min(eps)
    return x / norm
