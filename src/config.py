"""
Configuration definitions, loading and validation utilities.

This module defines structured dataclasses that capture all runtime
configuration for models, data pipelines, training, and evaluation. It
provides a single entry point `load_config` which reads a YAML file,
applies the values into the dataclass hierarchy, and validates required
constraints described in the project implementation spec.

Why this module exists:
- Keep configuration typed and discoverable (IDE help, defaults).
- Enforce cross-field invariants (e.g. `d_model == 4 * d_s` for structured
    models) early to fail fast on misconfigured runs.
- Allow scheduler-friendly scripts to accept a single `--config` YAML and
    produce deterministic, reproducible runs.

Usage:
        cfg = load_config('configs/structured_small.yaml')
        # then pass `cfg` to training/evaluation entry points
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class ModelConfig:
    """Model hyperparameters for both baseline and structured variants."""

    model_type: str = "baseline"  # baseline | structured
    vocab_size: int = 30522
    max_position_embeddings: int = 256
    dropout: float = 0.1

    # Baseline parameters
    d_model: int = 192
    num_heads: int = 4

    # Shared depth/width parameters
    num_layers: int = 6
    d_ff: int = 768

    # Structured parameters
    d_s: int = 48
    d_v: int = 96
    alpha: float = 0.5
    householder_eps: float = 1e-6
    d_readout: int = 192
    retrieval_lambda: float = 0.5
    structured_num_attention_sublayers: int = 1
    structured_ffn_after_every: int = 1


@dataclass
class DataConfig:
    """Data and tokenization settings."""

    tokenizer_name: str = "bert-base-uncased"
    train_path: str = ""
    valid_path: str = ""
    retrieval_train_path: str = ""
    retrieval_eval_path: str = ""
    max_sequence_length: int = 256
    num_workers: int = 2
    pad_to_multiple_of: int = 8

    # MLM dynamic masking parameters
    mlm_probability: float = 0.15
    mask_replace_prob: float = 0.8
    random_replace_prob: float = 0.1


@dataclass
class TrainingConfig:
    """Training loop and optimizer settings."""

    stage: str = "mlm"  # mlm | contrastive
    output_dir: str = "outputs"
    run_name: str = "default"

    per_device_batch_size: int = 8
    grad_accum_steps: int = 4
    max_steps: int = 1000
    save_steps: int = 500
    log_steps: int = 50
    eval_steps: int = 500

    lr: float = 3e-4
    weight_decay: float = 0.01
    warmup_steps: int = 100
    max_grad_norm: float = 1.0

    temperature: float = 0.05

    # Precision policy: bf16 if available, otherwise fp16.
    precision: str = "auto"
    use_activation_checkpointing: bool = False

    resume_from: str = ""
    seed: int = 42


@dataclass
class EvalConfig:
    """Retrieval evaluation settings."""

    query_path: str = ""
    corpus_path: str = ""
    qrels_path: str = ""
    batch_size: int = 64
    recall_ks: list[int] = field(default_factory=lambda: [1, 5, 10])
    # Preferred key for structured retrieval scoring mode in evaluation.
    # Values: default, doc_operator, symmetric_operator, structured_state_cosine
    structured_similarity_mode: str = ""
    # For structured eval: "default" (u+M composite) or
    # "structured_state_cosine" (diagnostic full-state pooled cosine).
    # Kept for backward compatibility with existing configs.
    structured_eval_mode: str = "default"


@dataclass
class ExperimentConfig:
    """Top-level project configuration."""

    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    evaluation: EvalConfig = field(default_factory=EvalConfig)


class ConfigError(ValueError):
    """Raised when a config value breaks required constraints."""


def _update_dataclass(obj: Any, updates: dict[str, Any]) -> Any:
    """Recursively update dataclass fields from a dictionary."""
    for key, value in updates.items():
        if not hasattr(obj, key):
            raise ConfigError(f"Unknown config key: {key}")
        current = getattr(obj, key)
        if hasattr(current, "__dataclass_fields__") and isinstance(value, dict):
            _update_dataclass(current, value)
        else:
            setattr(obj, key, value)
    return obj


def _validate(cfg: ExperimentConfig) -> None:
    
    if cfg.model.model_type not in {"baseline", "structured"}:
        raise ConfigError("model.model_type must be 'baseline' or 'structured'")

    if cfg.training.stage not in {"mlm", "contrastive"}:
        raise ConfigError("training.stage must be 'mlm' or 'contrastive'")

    if cfg.training.precision not in {"auto", "bf16", "fp16", "fp32"}:
        raise ConfigError("training.precision must be one of: auto, bf16, fp16, fp32")

    if cfg.model.vocab_size <= 0:
        raise ConfigError("model.vocab_size must be positive")
    if cfg.model.max_position_embeddings <= 0:
        raise ConfigError("model.max_position_embeddings must be positive")
    if not 0.0 <= cfg.model.dropout < 1.0:
        raise ConfigError("model.dropout must be in [0, 1)")
    if cfg.model.num_layers <= 0:
        raise ConfigError("model.num_layers must be positive")
    if cfg.model.d_model <= 0:
        raise ConfigError("model.d_model must be positive")
    if cfg.model.d_ff <= 0:
        raise ConfigError("model.d_ff must be positive")
    if cfg.model.num_heads <= 0:
        raise ConfigError("model.num_heads must be positive")
    if cfg.model.d_model % cfg.model.num_heads != 0:
        raise ConfigError("model.d_model must be divisible by model.num_heads")

    if cfg.data.max_sequence_length <= 0:
        raise ConfigError("data.max_sequence_length must be positive")
    if cfg.data.max_sequence_length > cfg.model.max_position_embeddings:
        raise ConfigError(
            "data.max_sequence_length must be <= model.max_position_embeddings"
        )
    if cfg.data.num_workers < 0:
        raise ConfigError("data.num_workers must be non-negative")
    if cfg.data.pad_to_multiple_of <= 0:
        raise ConfigError("data.pad_to_multiple_of must be positive")

    if not (0.0 <= cfg.data.mlm_probability <= 1.0):
        raise ConfigError("data.mlm_probability must be in [0, 1]")
    if not (0.0 <= cfg.data.mask_replace_prob <= 1.0):
        raise ConfigError("data.mask_replace_prob must be in [0, 1]")
    if not (0.0 <= cfg.data.random_replace_prob <= 1.0):
        raise ConfigError("data.random_replace_prob must be in [0, 1]")
    if cfg.data.mask_replace_prob + cfg.data.random_replace_prob > 1.0:
        raise ConfigError(
            "data.mask_replace_prob + data.random_replace_prob must be <= 1"
        )

    if cfg.training.per_device_batch_size <= 0:
        raise ConfigError("training.per_device_batch_size must be positive")
    if cfg.training.grad_accum_steps <= 0:
        raise ConfigError("training.grad_accum_steps must be positive")
    if cfg.training.max_steps <= 0:
        raise ConfigError("training.max_steps must be positive")
    if cfg.training.save_steps <= 0:
        raise ConfigError("training.save_steps must be positive")
    if cfg.training.log_steps <= 0:
        raise ConfigError("training.log_steps must be positive")
    if cfg.training.eval_steps <= 0:
        raise ConfigError("training.eval_steps must be positive")
    if cfg.training.lr <= 0:
        raise ConfigError("training.lr must be positive")
    if cfg.training.weight_decay < 0:
        raise ConfigError("training.weight_decay must be non-negative")
    if cfg.training.warmup_steps < 0:
        raise ConfigError("training.warmup_steps must be non-negative")
    if cfg.training.max_grad_norm <= 0:
        raise ConfigError("training.max_grad_norm must be positive")
    if cfg.training.temperature <= 0:
        raise ConfigError("training.temperature must be positive")

    if cfg.evaluation.batch_size <= 0:
        raise ConfigError("evaluation.batch_size must be positive")
    if not cfg.evaluation.recall_ks:
        raise ConfigError("evaluation.recall_ks must not be empty")
    if any(k <= 0 for k in cfg.evaluation.recall_ks):
        raise ConfigError("all evaluation.recall_ks values must be positive")
    valid_structured_modes = {
        "default",
        "doc_operator",
        "symmetric_operator",
        "structured_state_cosine",
    }
    if cfg.evaluation.structured_eval_mode not in valid_structured_modes:
        raise ConfigError(
            "evaluation.structured_eval_mode must be one of: "
            "default, doc_operator, symmetric_operator, structured_state_cosine"
        )
    if cfg.evaluation.structured_similarity_mode:
        if cfg.evaluation.structured_similarity_mode not in valid_structured_modes:
            raise ConfigError(
                "evaluation.structured_similarity_mode must be one of: "
                "default, doc_operator, symmetric_operator, structured_state_cosine"
            )

    if cfg.model.model_type == "structured":
        if cfg.model.d_s <= 0:
            raise ConfigError("model.d_s must be positive")
        if cfg.model.d_v <= 0:
            raise ConfigError("model.d_v must be positive")
        if cfg.model.d_readout <= 0:
            raise ConfigError("model.d_readout must be positive")
        if cfg.model.householder_eps <= 0:
            raise ConfigError("model.householder_eps must be positive")
        if cfg.model.d_model != 4 * cfg.model.d_s:
            raise ConfigError("For structured model, d_model must be 4 * d_s")
        if not (0.0 <= cfg.model.alpha <= 1.0):
            raise ConfigError("model.alpha must be in [0,1]")
        if not (0.0 <= cfg.model.retrieval_lambda <= 1.0):
            raise ConfigError("model.retrieval_lambda must be in [0,1]")
        if cfg.model.structured_num_attention_sublayers < 1:
            raise ConfigError("model.structured_num_attention_sublayers must be >= 1")
        if cfg.model.structured_ffn_after_every < 1:
            raise ConfigError("model.structured_ffn_after_every must be >= 1")


def load_config(config_path: str | Path) -> ExperimentConfig:
    """Load YAML config into a validated ExperimentConfig instance."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    cfg = ExperimentConfig()
    _update_dataclass(cfg, raw)
    _validate(cfg)
    return cfg
