"""
Optimizer builder.

This module exposes a small helper to construct an AdamW optimizer with
two parameter groups: one with weight decay applied and one without.
By convention we avoid applying weight decay to bias and normalization
parameters which has been shown to improve training stability.
"""

from __future__ import annotations

import torch
from torch import nn


def build_adamw(model: nn.Module, lr: float, weight_decay: float) -> torch.optim.Optimizer:
    """Create AdamW optimizer.

    The parameter groups keep LayerNorm and bias terms without weight decay.
    """
    decay_params = []
    no_decay_params = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        # Heuristic: treat any param with 'bias' or containing 'norm' as
        # no-decay. This keeps LayerNorm/bias parameters out of weight decay.
        if name.endswith("bias") or "norm" in name.lower():
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    param_groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(param_groups, lr=lr, betas=(0.9, 0.999), eps=1e-8)
