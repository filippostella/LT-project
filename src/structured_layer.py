"""Structured encoder layer implementation.

This module follows the specification:
- token state is [u; d; p; q]
- M_j = D_j H(p_j) H(q_j)
- score z_ij = u_i^T M_j u_i / sqrt(d_s)
- split output update for (u, d, p, q)
"""

from __future__ import annotations

import math

import torch
from torch import nn

from src.models.householder import householder_matrix


class StructuredAttentionBlock(nn.Module):
    """Structured attention operating on full token state.

    This block implements the asymmetric score described in the spec:

        z_ij = u_i^T M_j u_i / sqrt(d_s)

    where each source token j contributes a matrix M_j = D_j H(p_j) H(q_j)
    and queries are constructed from target `u_i`. The attention weights
    are then used to aggregate value vectors produced from the full token
    state and mapped back to split updates for (u, d, p, q).
    """

    def __init__(self, d_s: int, d_v: int, alpha: float, householder_eps: float, dropout: float):
        super().__init__()
        self.d_s = d_s
        self.d_v = d_v
        self.alpha = alpha
        self.householder_eps = householder_eps

        self.value_proj = nn.Linear(4 * d_s, d_v)
        self.out_u = nn.Linear(d_v, d_s)
        self.out_d = nn.Linear(d_v, d_s)
        self.out_p = nn.Linear(d_v, d_s)
        self.out_q = nn.Linear(d_v, d_s)
        self.dropout = nn.Dropout(dropout)

    def split_state(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        # Split last dimension into four equal parts: u, d, p, q.
        return torch.chunk(x, 4, dim=-1)

    def build_token_matrices(self, d: torch.Tensor, p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        # D = Diag(1 + alpha * tanh(d)) keeps diagonal entries bounded and positive.
        diag = 1.0 + self.alpha * torch.tanh(d)
        # diag: [B, T, d_s]
        D = torch.diag_embed(diag)  # [B, T, d_s, d_s]

        # Householder factors: Hp, Hq are orthogonal-ish matrices
        Hp = householder_matrix(p, eps=self.householder_eps)
        Hq = householder_matrix(q, eps=self.householder_eps)
        R = Hp @ Hq

        # Final token matrix M_j = D_j R_j
        return D @ R

    def forward(self, x_norm: torch.Tensor, attention_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # x_norm is the normalized full token state [B, T, 4*d_s]
        u, d, p, q = self.split_state(x_norm)

        # Build per-token matrices M_j for all tokens in the batch
        M = self.build_token_matrices(d, p, q)  # [B, T, d_s, d_s]

        # Compute z_ij = u_i^T M_j u_i / sqrt(d_s).
        # We first compute M_j u_i for all i,j via einsum then contract with u_i.
        # mu: [B, T(query), T(source), d_s]
        mu = torch.einsum("bjde,bie->bijd", M, u)
        # scores: [B, T, T]
        scores = torch.einsum("bijd,bid->bij", mu, u) / math.sqrt(self.d_s)

        # Mask source tokens (the j dimension). Padding tokens cannot be attended.
        src_valid = attention_mask.bool().unsqueeze(1)  # [B, 1, T]
        mask_value = torch.finfo(scores.dtype).min
        scores = scores.masked_fill(~src_valid, mask_value)

        # Softmax over source tokens to obtain attention weights
        attn = torch.softmax(scores, dim=-1)

        # Project the full normalized state into values and aggregate messages
        values = self.value_proj(x_norm)  # [B, T, d_v]
        message = torch.einsum("bij,bjd->bid", attn, values)

        # Map the message back into split deltas for the structured state
        delta_u = self.out_u(message)
        delta_d = self.out_d(message)
        delta_p = self.out_p(message)
        delta_q = self.out_q(message)

        delta = torch.cat([delta_u, delta_d, delta_p, delta_q], dim=-1)

        # Do not update padded query positions.
        query_valid = attention_mask.bool().unsqueeze(-1).to(delta.dtype)  # [B, T, 1]
        delta = delta * query_valid

        # For inspection/debugging: padded query rows have zero attention.
        attn = attn * query_valid

        return self.dropout(delta), attn


class StructuredEncoderLayer(nn.Module):
    """Pre-norm structured encoder layer with attention and FFN residual blocks."""

    def __init__(
        self,
        d_s: int,
        d_v: int,
        d_ff: int,
        alpha: float,
        householder_eps: float,
        dropout: float,
        structured_num_attention_sublayers: int = 1,
        structured_ffn_after_every: int = 1,
    ):
        super().__init__()
        state_size = 4 * d_s

        self.structured_num_attention_sublayers = structured_num_attention_sublayers
        self.structured_ffn_after_every = structured_ffn_after_every
        self._stacked_variant = not (
            structured_num_attention_sublayers == 1 and structured_ffn_after_every == 1
        )

        if not self._stacked_variant:
            # Keep legacy module names and parameter structure unchanged for
            # default behavior and backward-compatible checkpoint loading.
            self.norm1 = nn.LayerNorm(state_size)
            self.attn = StructuredAttentionBlock(d_s, d_v, alpha, householder_eps, dropout)

            self.norm2 = nn.LayerNorm(state_size)
            self.ffn = nn.Sequential(
                nn.Linear(state_size, d_ff),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_ff, state_size),
                nn.Dropout(dropout),
            )
        else:
            self.attn_norms = nn.ModuleList(
                [nn.LayerNorm(state_size) for _ in range(structured_num_attention_sublayers)]
            )
            self.structured_attns = nn.ModuleList(
                [
                    StructuredAttentionBlock(d_s, d_v, alpha, householder_eps, dropout)
                    for _ in range(structured_num_attention_sublayers)
                ]
            )

            num_ffn_blocks = (
                structured_num_attention_sublayers + structured_ffn_after_every - 1
            ) // structured_ffn_after_every
            self.ffn_norms = nn.ModuleList([nn.LayerNorm(state_size) for _ in range(num_ffn_blocks)])
            self.ffns = nn.ModuleList(
                [
                    nn.Sequential(
                        nn.Linear(state_size, d_ff),
                        nn.GELU(),
                        nn.Dropout(dropout),
                        nn.Linear(d_ff, state_size),
                        nn.Dropout(dropout),
                    )
                    for _ in range(num_ffn_blocks)
                ]
            )

    def forward(self, x: torch.Tensor, attention_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        query_valid = attention_mask.bool().unsqueeze(-1).to(x.dtype)

        if not self._stacked_variant:
            # Pre-norm attention sublayer
            y = self.norm1(x)
            delta, attn = self.attn(y, attention_mask)
            # Residual add of the structured-state delta
            x = x + (delta * query_valid)

            # Pre-norm FFN sublayer that operates on the full concatenated state
            y = self.norm2(x)
            ffn_update = self.ffn(y)
            # Keep padded query positions unchanged across the whole layer.
            x = x + (ffn_update * query_valid)
            return x, attn

        attn_count = 0
        ffn_count = 0
        last_attn = None

        for k in range(self.structured_num_attention_sublayers):
            y = self.attn_norms[k](x)
            delta, attn = self.structured_attns[k](y, attention_mask)
            x = x + (delta * query_valid)
            last_attn = attn
            attn_count += 1

            if attn_count % self.structured_ffn_after_every == 0:
                y = self.ffn_norms[ffn_count](x)
                ffn_update = self.ffns[ffn_count](y)
                x = x + (ffn_update * query_valid)
                ffn_count += 1

        if attn_count % self.structured_ffn_after_every != 0:
            y = self.ffn_norms[ffn_count](x)
            ffn_update = self.ffns[ffn_count](y)
            x = x + (ffn_update * query_valid)

        if last_attn is None:
            raise RuntimeError("No structured attention sublayer executed.")
        return x, last_attn
