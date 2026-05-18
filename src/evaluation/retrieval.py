"""
Similarity and ranking helpers for retrieval evaluation.

This module contains small numerical helpers for computing the baseline
cosine similarity and the structured composite similarity (vector +
matrix/Frobenius term). It also provides lightweight heap-based helpers
to produce top-k candidate lists incrementally by consuming corpus shards
so the full similarity matrix need never be materialized.
"""

from __future__ import annotations

import heapq
from collections.abc import Iterable

import torch

from src.models.pooling import frobenius_normalize, l2_normalize


def baseline_similarity(query_u: torch.Tensor, corpus_u: torch.Tensor) -> torch.Tensor:
    """Cosine similarity matrix for baseline pooled vectors."""
    # Normalize then compute efficient matrix product for pairwise cosine.
    q = l2_normalize(query_u)
    c = l2_normalize(corpus_u)
    return q @ c.transpose(0, 1)


def structured_similarity(
    query_u: torch.Tensor,
    query_m: torch.Tensor,
    corpus_u: torch.Tensor,
    corpus_m: torch.Tensor,
    lam: float,
) -> torch.Tensor:
    """Composite similarity from vector cosine and Frobenius cosine."""
    # Vector term: standard cosine between pooled u vectors
    q_u = l2_normalize(query_u)
    c_u = l2_normalize(corpus_u)
    cu = q_u @ c_u.transpose(0, 1)

    # Matrix term: Frobenius-normalize each matrix, flatten and compute dot
    q_m = frobenius_normalize(query_m).flatten(start_dim=1)
    c_m = frobenius_normalize(corpus_m).flatten(start_dim=1)
    cf = q_m @ c_m.transpose(0, 1)

    # Weighted combination of the two terms
    return lam * cu + (1.0 - lam) * cf


def m_frobenius_similarity(query_m: torch.Tensor, corpus_m: torch.Tensor) -> torch.Tensor:
    """Matrix-only Frobenius cosine similarity with output shape [Q, N]."""
    q_m = frobenius_normalize(query_m).flatten(start_dim=1)
    c_m = frobenius_normalize(corpus_m).flatten(start_dim=1)
    return q_m @ c_m.transpose(0, 1)


def doc_operator_similarity(
    query_u: torch.Tensor,
    corpus_m: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Operator-aware score q->d: u_q^T M_d u_q, shape [Q, N]."""
    eps_safe = max(eps, torch.finfo(corpus_m.dtype).eps)
    u_q_norm = l2_normalize(query_u, eps=eps_safe)
    m_d_norm = corpus_m / torch.linalg.norm(corpus_m, dim=(-2, -1), keepdim=True).clamp_min(eps_safe)
    return torch.einsum("qd,ndk,qk->qn", u_q_norm, m_d_norm, u_q_norm)


def symmetric_operator_similarity(
    query_u: torch.Tensor,
    query_m: torch.Tensor,
    corpus_u: torch.Tensor,
    corpus_m: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Symmetric operator score: 0.5*(u_q^T M_d u_q + u_d^T M_q u_d)."""
    eps_safe = max(eps, torch.finfo(query_m.dtype).eps, torch.finfo(corpus_m.dtype).eps)
    u_q_norm = l2_normalize(query_u, eps=eps_safe)
    u_d_norm = l2_normalize(corpus_u, eps=eps_safe)
    m_q_norm = query_m / torch.linalg.norm(query_m, dim=(-2, -1), keepdim=True).clamp_min(eps_safe)
    m_d_norm = corpus_m / torch.linalg.norm(corpus_m, dim=(-2, -1), keepdim=True).clamp_min(eps_safe)
    q_to_d = torch.einsum("qd,ndk,qk->qn", u_q_norm, m_d_norm, u_q_norm)
    d_to_q = torch.einsum("nd,qdk,nk->qn", u_d_norm, m_q_norm, u_d_norm)
    return 0.5 * (q_to_d + d_to_q)


def update_topk_heaps(
    heaps: dict[str, list[tuple[float, str]]],
    query_ids: list[str],
    corpus_ids: list[str],
    score_matrix: torch.Tensor,
    k: int,
) -> None:
    """Update per-query top-k heaps with scores from one corpus shard."""
    # For each query in the batch, select local top-k from the shard and
    # maintain a min-heap of global top-k candidates.
    for qi, qid in enumerate(query_ids):
        row = score_matrix[qi]
        local_k = min(k, row.numel())
        top_vals, top_idx = torch.topk(row, k=local_k, dim=-1)

        heap = heaps.setdefault(qid, [])
        for val, idx in zip(top_vals.tolist(), top_idx.tolist()):
            doc_id = corpus_ids[idx]
            item = (float(val), doc_id)
            if len(heap) < k:
                heapq.heappush(heap, item)
            else:
                # Pushpop keeps the heap size bounded to k while preserving
                # the top scoring elements when sorted later.
                heapq.heappushpop(heap, item)


def finalize_rankings(heaps: dict[str, list[tuple[float, str]]]) -> dict[str, list[str]]:
    """Convert top-k heaps into sorted ranking lists (best score first)."""
    rankings: dict[str, list[str]] = {}
    for qid, heap in heaps.items():
        ordered = sorted(heap, key=lambda x: x[0], reverse=True)
        rankings[qid] = [doc_id for _, doc_id in ordered]
    return rankings
