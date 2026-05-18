"""
MLM readout heads used by baseline and structured encoders.

Two small classes provide the final mapping from hidden/token-state
representations to vocabulary logits used for masked language modeling.

- `StandardMLMHead` is a compact BERT-like readout for the baseline model
    and operates on `[B, T, d_model]` hidden states.
- `StructuredMLMHead` reads the full structured token state `[B, T, 4*d_s]`
    into an intermediate `d_readout` space before projecting to the
    vocabulary logits. This ensures MLM supervision depends on the full
    structured state (u, d, p, q) as required by the spec.
"""

from __future__ import annotations

import torch
from torch import nn


class StandardMLMHead(nn.Module):
    """BERT-style two-stage MLM head for baseline hidden states."""

    def __init__(self, hidden_size: int, vocab_size: int):
        super().__init__()
        self.proj = nn.Linear(hidden_size, hidden_size)
        self.act = nn.GELU()
        self.norm = nn.LayerNorm(hidden_size)
        self.decoder = nn.Linear(hidden_size, vocab_size)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        # Typical two-stage readout: project -> non-linearity -> normalization
        x = self.proj(hidden_states)
        x = self.act(x)
        x = self.norm(x)
        return self.decoder(x)


class StructuredMLMHead(nn.Module):
    """MLM head that reads the full structured token state [u; d; p; q]."""

    def __init__(self, state_size: int, d_readout: int, vocab_size: int):
        super().__init__()
        self.readout = nn.Linear(state_size, d_readout)
        self.act = nn.GELU()
        self.norm = nn.LayerNorm(d_readout)
        self.decoder = nn.Linear(d_readout, vocab_size)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        # Read the full structured state and map to vocabulary logits.
        r = self.readout(state)
        r = self.act(r)
        r = self.norm(r)
        return self.decoder(r)
