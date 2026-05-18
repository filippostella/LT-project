"""
Structured encoder implementation and retrieval helpers.

This module implements the structured encoder described in the project
specification. The structured encoder represents each token state as a
concatenation [u; d; p; q] where:

- `u` is a vector used in scoring and pooling
- `d` parametrizes a diagonal gating matrix
- `p`, `q` are Householder vectors used to construct an orthogonal factor

Main responsibilities of this module:
- build token and positional embeddings and project them into the structured
    token-state space
- run a stack of `StructuredEncoderLayer` layers (attention + FFN on the
    structured state)
- expose helpers to split the final state, reconstruct per-token matrices,
    and produce pooled chunk representations (vector and matrix)

The implementation keeps numerical details (Householder construction,
diagonal gating) localized and provides small, testable helpers used by
training and retrieval code.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from src.models.householder import householder_matrix
from src.models.mlm_head import StructuredMLMHead
from src.models.pooling import l2_normalize, masked_mean_pool, masked_mean_pool_matrix
from src.models.structured_layer import StructuredEncoderLayer


class StructuredEncoder(nn.Module):
    """Encoder with token states split as [u; d; p; q]."""

    def __init__(
        self,
        vocab_size: int,
        max_position_embeddings: int,
        d_model: int,
        d_s: int,
        d_v: int,
        num_layers: int,
        d_ff: int,
        dropout: float,
        alpha: float,
        householder_eps: float,
        d_readout: int,
        structured_num_attention_sublayers: int = 1,
        structured_ffn_after_every: int = 1,
        use_activation_checkpointing: bool = False,
    ):
        super().__init__()
        self.d_s = d_s
        self.alpha = alpha
        self.householder_eps = householder_eps
        self.use_activation_checkpointing = use_activation_checkpointing

        state_size = 4 * d_s

        if d_model != state_size:
            raise ValueError(
                f"For version 1, structured d_model must equal 4 * d_s. "
                f"Got d_model={d_model}, 4*d_s={state_size}."
            )

        self.max_position_embeddings = max_position_embeddings

        self.token_embed = nn.Embedding(vocab_size, d_model)
        self.pos_embed = nn.Embedding(max_position_embeddings, d_model)
        self.input_proj = nn.Linear(d_model, state_size)
        self.embed_dropout = nn.Dropout(dropout)

        self.layers = nn.ModuleList(
            [
                StructuredEncoderLayer(
                    d_s,
                    d_v,
                    d_ff,
                    alpha,
                    householder_eps,
                    dropout,
                    structured_num_attention_sublayers=structured_num_attention_sublayers,
                    structured_ffn_after_every=structured_ffn_after_every,
                )
                for _ in range(num_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(state_size)
        self.mlm_head = StructuredMLMHead(state_size, d_readout, vocab_size)

    def _layer_forward(self, layer: StructuredEncoderLayer, x: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        x, _ = layer(x, attention_mask)
        return x

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        bsz, seq_len = input_ids.shape

        if seq_len > self.max_position_embeddings:
            raise ValueError(
                f"Sequence length {seq_len} exceeds max_position_embeddings "
                f"{self.max_position_embeddings}."
            )

        positions = torch.arange(seq_len, device=input_ids.device).unsqueeze(0).expand(bsz, seq_len)

        x = self.token_embed(input_ids) + self.pos_embed(positions)
        x = self.input_proj(x)
        x = self.embed_dropout(x)

        for layer in self.layers:
            if self.use_activation_checkpointing and self.training:
                x = checkpoint(self._layer_forward, layer, x, attention_mask, use_reentrant=False)
            else:
                x, _ = layer(x, attention_mask)

        return self.final_norm(x)

    def split_state(self, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return torch.chunk(state, 4, dim=-1)

    def token_matrices_from_state(self, state: torch.Tensor) -> torch.Tensor:
        _, d, p, q = self.split_state(state)
        diag = 1.0 + self.alpha * torch.tanh(d)
        D = torch.diag_embed(diag)
        Hp = householder_matrix(p, eps=self.householder_eps)
        Hq = householder_matrix(q, eps=self.householder_eps)
        return D @ (Hp @ Hq)

    def mlm_logits(self, state: torch.Tensor) -> torch.Tensor:
        return self.mlm_head(state)

    def get_chunk_embedding(self, state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        raise RuntimeError(
            "StructuredEncoder does not expose a single vector chunk embedding by default. "
            "Use get_chunk_structured_repr(state, attention_mask), which returns "
            "(pooled_u, pooled_m), and score it with the composite structured similarity."
        )

    def get_chunk_structured_repr(self, state: torch.Tensor, attention_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        u, _, _, _ = self.split_state(state)
        pooled_u = l2_normalize(masked_mean_pool(u, attention_mask))
        token_mats = self.token_matrices_from_state(state)
        pooled_m = masked_mean_pool_matrix(token_mats, attention_mask)
        return pooled_u, pooled_m
