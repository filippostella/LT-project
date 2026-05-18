"""
Collators for MLM and retrieval.

Key design goals:
- dynamic padding for memory efficiency (pad only to batch longest)
- perform MLM masking in the collator so the dataset can stay simple

The collators return tensors ready to be moved to device by the training
loop. Masking probabilities and replacement behavior follow standard BERT
conventions (80% [MASK], 10% random token, 10% unchanged).
"""

from __future__ import annotations

import torch


class MLMCollator:
    """Dynamic padding + dynamic masking for BERT-style MLM."""

    def __init__(
        self,
        tokenizer,
        max_length: int,
        mlm_probability: float = 0.15,
        mask_replace_prob: float = 0.8,
        random_replace_prob: float = 0.1,
        pad_to_multiple_of: int | None = 8,
    ):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.mlm_probability = mlm_probability
        self.mask_replace_prob = mask_replace_prob
        self.random_replace_prob = random_replace_prob
        self.pad_to_multiple_of = pad_to_multiple_of

    def __call__(self, batch: list[dict[str, str]]) -> dict[str, torch.Tensor]:
        texts = [item["text"] for item in batch]
        encoded = self.tokenizer(
            texts,
            truncation=True,
            max_length=self.max_length,
            padding=True,
            pad_to_multiple_of=self.pad_to_multiple_of,
            return_tensors="pt",
        )

        input_ids = encoded["input_ids"]
        attention_mask = encoded["attention_mask"]
        labels = input_ids.clone()

        # Build a per-position probability matrix and exclude special/pad tokens
        probability_matrix = torch.full(labels.shape, self.mlm_probability)
        special_mask = torch.zeros_like(input_ids, dtype=torch.bool)

        for special_id in self.tokenizer.all_special_ids:
            special_mask |= input_ids.eq(special_id)

        # Never mask padding and special tokens.
        probability_matrix.masked_fill_(special_mask | attention_mask.eq(0), 0.0)
        masked_indices = torch.bernoulli(probability_matrix).bool()

        # Labels are only defined for masked positions; others set to -100
        labels[~masked_indices] = -100

        # Decide replacement modality per masked position
        replace_prob = torch.rand(labels.shape)

        # 80% -> replace with [MASK]
        indices_replaced = masked_indices & (replace_prob < self.mask_replace_prob)
        input_ids[indices_replaced] = self.tokenizer.mask_token_id

        # 10% -> random token
        random_threshold = self.mask_replace_prob + self.random_replace_prob
        indices_random = masked_indices & (replace_prob >= self.mask_replace_prob) & (
            replace_prob < random_threshold
        )
        random_tokens = torch.randint(len(self.tokenizer), labels.shape, dtype=torch.long)

        # Avoid replacing masked positions with special tokens.
        if self.tokenizer.all_special_ids:
            special_random = torch.zeros_like(random_tokens, dtype=torch.bool)
            for special_id in self.tokenizer.all_special_ids:
                special_random |= random_tokens.eq(special_id)

            while special_random.any():
                random_tokens[special_random] = torch.randint(
                    len(self.tokenizer),
                    (int(special_random.sum().item()),),
                    dtype=torch.long,
                )
                special_random = torch.zeros_like(random_tokens, dtype=torch.bool)
                for special_id in self.tokenizer.all_special_ids:
                    special_random |= random_tokens.eq(special_id)

        input_ids[indices_random] = random_tokens[indices_random]


        # Remaining 10% of masked positions are left unchanged.
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "mlm_labels": labels,
        }


class RetrievalCollator:
    """Collator for anchor-positive pairs with independent dynamic padding."""

    def __init__(self, tokenizer, max_length: int, pad_to_multiple_of: int | None = 8):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.pad_to_multiple_of = pad_to_multiple_of

    def __call__(self, batch: list[dict[str, str]]) -> dict[str, torch.Tensor]:
        anchors = [item["anchor"] for item in batch]
        positives = [item["positive"] for item in batch]

        a = self.tokenizer(
            anchors,
            truncation=True,
            max_length=self.max_length,
            padding=True,
            pad_to_multiple_of=self.pad_to_multiple_of,
            return_tensors="pt",
        )
        p = self.tokenizer(
            positives,
            truncation=True,
            max_length=self.max_length,
            padding=True,
            pad_to_multiple_of=self.pad_to_multiple_of,
            return_tensors="pt",
        )

        # Return two independent padded batches for anchors and positives so
        # their lengths do not force additional padding across the pair.
        return {
            "anchor_input_ids": a["input_ids"],
            "anchor_attention_mask": a["attention_mask"],
            "positive_input_ids": p["input_ids"],
            "positive_attention_mask": p["attention_mask"],
        }
