"""
Factory functions to instantiate project models from config.

This thin factory centralizes the decision of which model class to
instantiate given the typed `ExperimentConfig`. Keeping the logic here
avoids duplicating model construction code across training and eval
entrypoints and makes it easy to extend the project with additional
model variants.
"""

from __future__ import annotations

from src.config import ExperimentConfig
from src.models.baseline_encoder import BaselineEncoder
from src.models.structured_encoder import StructuredEncoder


def build_model(cfg: ExperimentConfig):
    """Build baseline or structured model according to config.

    Returns a freshly initialized model (no weights are loaded here). The
    caller may later load checkpoints into the model if desired.
    """
    m = cfg.model
    if m.model_type == "baseline":
        return BaselineEncoder(
            vocab_size=m.vocab_size,
            max_position_embeddings=m.max_position_embeddings,
            d_model=m.d_model,
            num_layers=m.num_layers,
            num_heads=m.num_heads,
            d_ff=m.d_ff,
            dropout=m.dropout,
        )
    # Structured encoder expects d_model == 4 * d_s (validated by config)
    return StructuredEncoder(
        vocab_size=m.vocab_size,
        max_position_embeddings=m.max_position_embeddings,
        d_model=m.d_model,
        d_s=m.d_s,
        d_v=m.d_v,
        num_layers=m.num_layers,
        d_ff=m.d_ff,
        dropout=m.dropout,
        alpha=m.alpha,
        householder_eps=m.householder_eps,
        d_readout=m.d_readout,
        structured_num_attention_sublayers=m.structured_num_attention_sublayers,
        structured_ffn_after_every=m.structured_ffn_after_every,
        use_activation_checkpointing=cfg.training.use_activation_checkpointing,
    )
