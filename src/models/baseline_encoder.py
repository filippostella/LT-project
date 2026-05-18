"""
Baseline encoder: a compact encoder-only Transformer with MLM head.

This module provides a conservative, cluster-friendly Transformer encoder
implementation intended as the "baseline" model in the project. It is kept
simple and readable while matching the pre-norm architecture described in
the implementation spec. Key components:

- token + positional embeddings
- stack of pre-norm Transformer encoder layers (LayerNorm -> Attention -> FFN)
- final LayerNorm
- MLM readout head (see `src.models.mlm_head`) for masked-language-modeling
- masked-mean pooling and L2 normalization for retrieval embeddings

The small helper class `PreNormTransformerLayer` encapsulates one encoder
layer; `BaselineEncoder` composes multiple layers and exposes helper methods
for producing MLM logits and chunk embeddings used during retrieval.
"""

from __future__ import annotations

import torch
from torch import nn

from src.models.mlm_head import StandardMLMHead
from src.models.pooling import l2_normalize, masked_mean_pool


class PreNormTransformerLayer(nn.Module):
    """Minimal pre-norm Transformer encoder layer."""

    def __init__(self, d_model: int, num_heads: int, d_ff: int, dropout: float):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
        self.dropout1 = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        # MultiheadAttention uses True for masked (padding) positions.
        key_padding_mask = attention_mask.eq(0)

        valid_query = attention_mask.unsqueeze(-1).to(x.dtype)

        y = self.norm1(x)
        y, _ = self.attn(y, y, y, key_padding_mask=key_padding_mask, need_weights=False)
        y = y * valid_query
        x = x + self.dropout1(y)

        y = self.norm2(x)
        y = self.ffn(y)
        y = y * valid_query
        x = x + self.dropout2(y)
        return x


class BaselineEncoder(nn.Module):
    """Baseline encoder with MLM head and retrieval pooling helper."""

    def __init__(
        self,
        vocab_size: int,
        max_position_embeddings: int,
        d_model: int,
        num_layers: int,
        num_heads: int,
        d_ff: int,
        dropout: float,
    ):
        super().__init__()

        self.max_position_embeddings = max_position_embeddings
        
        self.token_embed = nn.Embedding(vocab_size, d_model)
        self.pos_embed = nn.Embedding(max_position_embeddings, d_model)
        self.embed_dropout = nn.Dropout(dropout)

        self.layers = nn.ModuleList(
            [PreNormTransformerLayer(d_model, num_heads, d_ff, dropout) for _ in range(num_layers)]
        )
        self.final_norm = nn.LayerNorm(d_model)
        self.mlm_head = StandardMLMHead(d_model, vocab_size)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        bsz, seq_len = input_ids.shape

        if seq_len > self.max_position_embeddings:
            raise ValueError(
                f"Sequence length {seq_len} exceeds max_position_embeddings "
                f"{self.max_position_embeddings}."
            )

        positions = torch.arange(seq_len, device=input_ids.device).unsqueeze(0).expand(bsz, seq_len)
        x = self.token_embed(input_ids) + self.pos_embed(positions)
        x = self.embed_dropout(x)
        valid_tokens = attention_mask.unsqueeze(-1).to(x.dtype)
        # Keep padded positions inert from the first layer onward.
        x = x * valid_tokens

        for layer in self.layers:
            x = layer(x, attention_mask)
            x = x * valid_tokens

        x = self.final_norm(x)
        # Ensure padded tokens remain exactly zero in exported hidden states.
        return x * valid_tokens

    def mlm_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.mlm_head(hidden_states)

    def get_chunk_embedding(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        pooled = masked_mean_pool(hidden_states, attention_mask)
        return l2_normalize(pooled)
