"""
Tokenizer helper shared across baseline and structured models.

This small factory wraps Hugging Face tokenizers to ensure a consistent
tokenizer configuration across training and evaluation scripts (e.g.
right-side padding). Keeping tokenizer construction centralized reduces
the chance of subtle mismatches between runs.
"""

from __future__ import annotations

from transformers import AutoTokenizer


class TokenizerFactory:
    """Factory that creates one shared tokenizer instance for all stages.

    Usage:
        tokenizer = TokenizerFactory.build('bert-base-uncased')
    """

    @staticmethod
    def build(tokenizer_name: str = "bert-base-uncased", max_length: int | None = None):
        if not tokenizer_name:
            tokenizer_name = "bert-base-uncased"
        # Use the fast tokenizer implementation where available for speed.
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, use_fast=True)
        # Align with the project choice: right padding for causal compatibility
        tokenizer.padding_side = "right"
        # Optional cap used by tests and by callers that want tokenizer-level
        # defaults aligned with config max sequence length.
        if max_length is not None:
            tokenizer.model_max_length = max_length
        return tokenizer
