"""
Training losses for MLM and retrieval contrastive fine-tuning.

This module provides small, easy-to-test loss building blocks used by the
training scripts. The contrastive loss is implemented as in-batch
InfoNCE (row-wise cross-entropy where the positive for row i is column i).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from src.models.pooling import frobenius_normalize, l2_normalize


def mlm_cross_entropy(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """MLM loss with ignore_index=-100.

    Args:
        logits: [B, T, vocab_size]
        labels: [B, T]
    """
    vocab_size = logits.shape[-1]
    # Flatten batch/time into a single dimension for cross-entropy.
    return F.cross_entropy(
    logits.reshape(-1, vocab_size),
    labels.reshape(-1),
    ignore_index=-100,
    )


def pairwise_cosine_similarity(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Compute pairwise cosine similarity matrix between two batches."""
    a_norm = l2_normalize(a)
    b_norm = l2_normalize(b)
    return a_norm @ b_norm.transpose(0, 1)


def pairwise_structured_similarity(
    u_a: torch.Tensor,
    m_a: torch.Tensor,
    u_b: torch.Tensor,
    m_b: torch.Tensor,
    lam: float,
) -> torch.Tensor:
    """Structured similarity matrix combining vector and matrix cosine terms.

    The implementation mirrors the evaluation similarity used by the
    retrieval pipeline: vector cosine between pooled `u` plus Frobenius
    cosine between pooled matrices, weighted by `lam`.
    """
    cu = pairwise_cosine_similarity(u_a, u_b)

    ma = frobenius_normalize(m_a).flatten(start_dim=1)
    mb = frobenius_normalize(m_b).flatten(start_dim=1)
    cf = ma @ mb.transpose(0, 1)

    return lam * cu + (1.0 - lam) * cf


def contrastive_inbatch_ce(similarity_matrix: torch.Tensor, temperature: float = 0.05) -> torch.Tensor:
    """InfoNCE-style row-wise cross entropy with diagonal positives.

    Args:
        similarity_matrix: [B, B] similarity scores between anchors (rows)
          and positives (columns).
        temperature: scaling factor for logits.
    """
    logits = similarity_matrix / temperature
    targets = torch.arange(logits.shape[0], device=logits.device)
    return F.cross_entropy(logits, targets)
