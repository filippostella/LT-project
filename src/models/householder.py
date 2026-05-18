"""
Utilities for Householder matrices used by the structured encoder.

This module implements the numerically-stable construction of a Householder
matrix from a vector v:

        H(v) = I - 2 v v^T / (||v||^2 + eps)

The structured encoder uses one or more Householder factors per token to
construct per-token orthogonal matrices. Implementing this as a small,
well-tested utility keeps the main model code readable and isolates
numerical details (broadcasting, shaping, epsilon stabilization).

Public API:
- householder_matrix(v, eps=1e-6): returns [..., D, D] shaped Householder matrices

Notes:
- Input `v` may be batched (leading dimensions preserved).
- The ``eps`` term prevents division by zero and stabilizes gradients for
    near-zero vectors.
"""

from __future__ import annotations

import torch


def householder_matrix(v: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Compute Householder matrix H(v) for a batch of vectors.

    H(v) = I - 2 vv^T / (||v||^2 + eps)

    Args:
        v: [..., D]
    Returns:
        H: [..., D, D]
    """
    d = v.shape[-1]
    eye = torch.eye(d, device=v.device, dtype=v.dtype)
    eye = eye.view(*([1] * (v.ndim - 1)), d, d)

    vv_t = v.unsqueeze(-1) @ v.unsqueeze(-2)
    denom = (v * v).sum(dim=-1, keepdim=True).unsqueeze(-1) + eps
    return eye - 2.0 * vv_t / denom
